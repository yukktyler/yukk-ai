import argparse
import hashlib
from pathlib import Path
import random

import torch

from yukk_ai.config import ModelConfig
from yukk_ai.model import YukkLanguageModel
from yukk_ai.tokenizer import UnicodeTokenizer


@torch.no_grad()
def estimate_loss(model, train_ids, val_ids, config, batch_size, device, batches=10):
    """Deterministic, evenly-spaced evaluation windows for comparable checkpoints."""
    was_training = model.training
    model.eval()
    results = {}
    try:
        for name, source in (("train", train_ids), ("validation", val_ids)):
            last_start = len(source) - config.block_size - 1
            if last_start < 0:
                raise ValueError(
                    f"{name} data must contain at least {config.block_size + 1} tokens; "
                    f"found {len(source)}."
                )
            window_count = min(batches * batch_size, last_start + 1)
            starts = torch.linspace(0, last_start, steps=window_count).round().long().unique()
            losses, token_count = 0.0, 0
            for offset in range(0, len(starts), batch_size):
                selected = starts[offset:offset + batch_size].tolist()
                x = torch.stack([source[i:i + config.block_size] for i in selected]).to(device)
                y = torch.stack([source[i + 1:i + config.block_size + 1] for i in selected]).to(device)
                _, loss = model(x, y)
                count = y.numel()
                losses += loss.item() * count
                token_count += count
            results[name] = losses / token_count
    finally:
        model.train(was_training)
    return results


def load_ids(path: Path, tokenizer: UnicodeTokenizer, label: str, minimum: int) -> torch.Tensor:
    if not path.exists():
        raise SystemExit(f"{label} file not found: {path}")
    encoded = tokenizer.encode(path.read_text(encoding="utf-8"))
    if len(encoded) <= minimum:
        raise SystemExit(f"{label} data needs more than {minimum} Unicode code points; found {len(encoded)}.")
    return torch.tensor(encoded, dtype=torch.long)


def main():
    parser = argparse.ArgumentParser(description="Train YUKK AI with a corpus-fitted Unicode tokenizer.")
    parser.add_argument("--data", default="data/processed/train.txt")
    parser.add_argument("--validation-data", default="data/processed/validation.txt")
    parser.add_argument("--validation-ratio", type=float, default=0.05)
    parser.add_argument("--vocab-data", default="data/instructions.jsonl", help="Approved instruction/response text used only to extend the tokenizer vocabulary.")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--resume", default="")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.eval_interval, args.eval_batches) < 1:
        raise SystemExit("steps, batch-size, eval-interval and eval-batches must be positive.")
    if not 0.01 <= args.validation_ratio <= 0.5:
        raise SystemExit("validation-ratio must be between 0.01 and 0.5.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    train_path = Path(args.data)
    if not train_path.is_file():
        raise SystemExit(f"Training file not found: {train_path}")
    train_text = train_path.read_text(encoding="utf-8")
    train_sha256 = hashlib.sha256(train_path.read_bytes()).hexdigest()
    validation_path = Path(args.validation_data) if args.validation_data else None

    resume_saved = None
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.is_file():
            raise SystemExit(f"Resume checkpoint not found: {resume_path}")
        resume_saved = torch.load(resume_path, map_location="cpu", weights_only=True)
        if "tokenizer" not in resume_saved:
            raise SystemExit("Legacy checkpoint has no Unicode tokenizer; start a new run instead of resuming.")

    if validation_path:
        if not validation_path.is_file():
            raise SystemExit(f"Validation file not found: {validation_path}")
        validation_text = validation_path.read_text(encoding="utf-8")
        validation_sha256 = hashlib.sha256(validation_path.read_bytes()).hexdigest()
    else:
        split = int(len(train_text) * (1.0 - args.validation_ratio))
        train_text, validation_text = train_text[:split], train_text[split:]
        validation_sha256 = hashlib.sha256(validation_text.encode("utf-8")).hexdigest()

    vocab_text = ""
    if args.vocab_data:
        vocab_path = Path(args.vocab_data)
        if vocab_path.is_file():
            import json
            rows = [json.loads(line) for line in vocab_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            vocab_text = "\\n".join(str(row.get(key, "")) for row in rows for key in ("instruction", "response"))
    tokenizer = UnicodeTokenizer.from_dict(resume_saved["tokenizer"]) if resume_saved else UnicodeTokenizer.fit(train_text + validation_text + vocab_text)
    config = ModelConfig(vocab_size=tokenizer.vocab_size, block_size=256)
    minimum = config.block_size + 1
    train_ids = load_ids_from_text(train_text, tokenizer, "Training", minimum)
    val_ids = load_ids_from_text(validation_text, tokenizer, "Validation", minimum)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = YukkLanguageModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    start_step, best_val_loss = 0, float("inf")
    if resume_saved:
        saved_config = ModelConfig.from_dict(resume_saved["config"])
        if saved_config.to_dict() != config.to_dict():
            raise SystemExit("Resume checkpoint model configuration does not match this run.")
        model.load_state_dict(resume_saved["model"], strict=True)
        optimizer.load_state_dict(resume_saved["optimizer"])
        start_step = int(resume_saved.get("step", 0))
        best_val_loss = float(resume_saved.get("best_validation_loss", float("inf")))
        if resume_saved.get("data_sha256") != {"train": train_sha256, "validation": validation_sha256}:
            raise SystemExit("Training data fingerprints differ from the resume checkpoint.")
        print(f"Resumed from {args.resume} at step {start_step}")

    def batch():
        starts = torch.randint(0, len(train_ids) - config.block_size - 1, (args.batch_size,))
        x = torch.stack([train_ids[i:i + config.block_size] for i in starts]).to(device)
        y = torch.stack([train_ids[i + 1:i + config.block_size + 1] for i in starts]).to(device)
        return x, y

    model.train()
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    latest_path, best_path = checkpoint_dir / "latest.pt", checkpoint_dir / "best.pt"
    for step in range(start_step + 1, start_step + args.steps + 1):
        x, y = batch()
        _, loss = model(x, y)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss; stopping.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == start_step + 1 or step % args.eval_interval == 0 or step == start_step + args.steps:
            metrics = estimate_loss(model, train_ids, val_ids, config, args.batch_size, device, args.eval_batches)
            print(f"step {step} | train_loss {metrics['train']:.4f} | val_loss {metrics['validation']:.4f} | device {device}")
            improved = metrics["validation"] < best_val_loss
            if improved:
                best_val_loss = metrics["validation"]
            payload = {
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "config": config.to_dict(), "tokenizer": tokenizer.to_dict(),
                "step": step, "best_validation_loss": best_val_loss,
                "data_sha256": {"train": train_sha256, "validation": validation_sha256},
                "training": {"steps": step, "seed": args.seed, "learning_rate": args.learning_rate,
                             "train_codepoints": len(train_ids), "validation_codepoints": len(val_ids),
                             "final_metrics": metrics, "tokenizer": "unicode_codepoint_v2",
                             "validation": "deterministic_evenly_spaced_windows"},
            }
            torch.save(payload, latest_path)
            if improved:
                torch.save(payload, best_path)
                print(f"New best checkpoint: {best_path}")
    print(f"Saved latest checkpoint: {latest_path}")
    print(f"Best validation loss: {best_val_loss:.4f} | checkpoint: {best_path}")


def load_ids_from_text(text, tokenizer, label, minimum):
    encoded = tokenizer.encode(text)
    if len(encoded) <= minimum:
        raise SystemExit(f"{label} data needs more than {minimum} Unicode code points; found {len(encoded)}.")
    return torch.tensor(encoded, dtype=torch.long)


if __name__ == "__main__":
    main()
