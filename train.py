import argparse
import hashlib
from pathlib import Path
import random

import torch

from yukk_ai.config import ModelConfig
from yukk_ai.model import YukkLanguageModel
from yukk_ai.tokenizer import ByteTokenizer


@torch.no_grad()
def estimate_loss(model, train_ids, val_ids, config, batch_size, device, batches=10):
    model.eval()
    results = {}
    for name, source in (("train", train_ids), ("validation", val_ids)):
        losses = []
        for _ in range(batches):
            starts = torch.randint(0, len(source) - config.block_size - 1, (batch_size,))
            x = torch.stack([source[i:i + config.block_size] for i in starts]).to(device)
            y = torch.stack([source[i + 1:i + config.block_size + 1] for i in starts]).to(device)
            _, loss = model(x, y)
            losses.append(loss.item())
        results[name] = sum(losses) / len(losses)
    model.train()
    return results


def load_ids(path: Path, tokenizer: ByteTokenizer, label: str, minimum: int) -> torch.Tensor:
    if not path.exists():
        raise SystemExit(f"{label} file not found: {path}")
    encoded = tokenizer.encode(path.read_text(encoding="utf-8"))
    if len(encoded) <= minimum:
        raise SystemExit(
            f"{label} data needs more than {minimum} UTF-8 bytes; found {len(encoded)}."
        )
    return torch.tensor(encoded, dtype=torch.long)


def main():
    parser = argparse.ArgumentParser(description="Train YUKK AI from random initialization.")
    parser.add_argument("--data", default="data/processed/train.txt")
    parser.add_argument("--validation-data", default="data/processed/validation.txt")
    parser.add_argument("--validation-ratio", type=float, default=0.05,
                        help="Used only when --validation-data is omitted.")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--resume", default="", help="Resume from a checkpoint containing model and optimizer state.")
    args = parser.parse_args()

    if args.steps < 1 or args.batch_size < 1 or args.eval_interval < 1 or args.eval_batches < 1:
        raise SystemExit("steps, batch-size, eval-interval and eval-batches must be positive.")
    if not 0.01 <= args.validation_ratio <= 0.5:
        raise SystemExit("validation-ratio must be between 0.01 and 0.5.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    tokenizer = ByteTokenizer()
    config = ModelConfig()
    minimum = config.block_size + 1
    train_path = Path(args.data)
    train_ids = load_ids(train_path, tokenizer, "Training", minimum)
    train_sha256 = hashlib.sha256(train_path.read_bytes()).hexdigest()

    if args.validation_data:
        validation_path = Path(args.validation_data)
        val_ids = load_ids(validation_path, tokenizer, "Validation", minimum)
        validation_sha256 = hashlib.sha256(validation_path.read_bytes()).hexdigest()
        validation_source = "separate_document_split"
    else:
        split_at = int(len(train_ids) * (1.0 - args.validation_ratio))
        val_ids = train_ids[split_at:]
        train_ids = train_ids[:split_at]
        if len(train_ids) <= minimum or len(val_ids) <= minimum:
            raise SystemExit("Data too small for the requested train/validation split.")
        validation_sha256 = hashlib.sha256(bytes(val_ids.tolist())).hexdigest()
        validation_source = "tail_split_fallback"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = YukkLanguageModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    start_step = 0
    best_val_loss = float("inf")
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.is_file():
            raise SystemExit(f"Resume checkpoint not found: {resume_path}")
        saved = torch.load(resume_path, map_location=device, weights_only=True)
        saved_config = ModelConfig.from_dict(saved["config"])
        if saved_config.to_dict() != config.to_dict():
            raise SystemExit("Resume checkpoint model configuration does not match this run.")
        model.load_state_dict(saved["model"], strict=True)
        if "optimizer" not in saved:
            raise SystemExit("Resume checkpoint has no optimizer state; use it as initialization, not --resume.")
        optimizer.load_state_dict(saved["optimizer"])
        start_step = int(saved.get("step", saved.get("training", {}).get("steps", 0)))
        best_val_loss = float(saved.get("best_validation_loss", float("inf")))
        previous_data = saved.get("data_sha256", {})
        if previous_data and previous_data != {"train": train_sha256, "validation": validation_sha256}:
            raise SystemExit("Training data fingerprints differ from the resume checkpoint.")
        print(f"Resumed from {resume_path} at step {start_step}")

    def batch():
        starts = torch.randint(0, len(train_ids) - config.block_size - 1, (args.batch_size,))
        x = torch.stack([train_ids[i:i + config.block_size] for i in starts]).to(device)
        y = torch.stack([train_ids[i + 1:i + config.block_size + 1] for i in starts]).to(device)
        return x, y

    model.train()
    metrics = {}
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    latest_path = checkpoint_dir / "latest.pt"
    best_path = checkpoint_dir / "best.pt"
    for step in range(start_step + 1, start_step + args.steps + 1):
        x, y = batch()
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % args.eval_interval == 0 or step == start_step + args.steps:
            metrics = estimate_loss(
                model, train_ids, val_ids, config, args.batch_size, device, args.eval_batches
            )
            print(
                f"step {step} | train_loss {metrics['train']:.4f} | "
                f"val_loss {metrics['validation']:.4f} | device {device}"
            )
            improved = metrics["validation"] < best_val_loss
            if improved:
                best_val_loss = metrics["validation"]
            payload = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": config.to_dict(),
                "step": step,
                "best_validation_loss": best_val_loss,
                "data_sha256": {"train": train_sha256, "validation": validation_sha256},
                "training": {
                    "steps": step,
                    "seed": args.seed,
                    "learning_rate": args.learning_rate,
                    "validation_source": validation_source,
                    "train_bytes": len(train_ids),
                    "validation_bytes": len(val_ids),
                    "final_metrics": metrics,
                },
            }
            torch.save(payload, latest_path)
            if improved:
                torch.save(payload, best_path)
                print(f"New best checkpoint: {best_path}")

    print(f"Saved latest checkpoint: {latest_path}")
    print(f"Best validation loss: {best_val_loss:.4f} | checkpoint: {best_path}")


if __name__ == "__main__":
    main()
