"""Response-only supervised fine-tuning for YUKK AI Unicode-token checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path
import random

import torch

from yukk_ai.config import ModelConfig
from yukk_ai.model import YukkLanguageModel
from yukk_ai.tokenizer import UnicodeTokenizer


def encode_example(row, tokenizer, block_size):
    prefix = f"### Instruction ({row['language']})\n{row['instruction'].strip()}\n### Response\n"
    prompt_ids = tokenizer.encode(prefix)
    response_ids = tokenizer.encode(row["response"].strip() + "\n")
    if getattr(tokenizer, "eos_id", None) is not None:
        response_ids.append(tokenizer.eos_id)
    if not response_ids:
        raise ValueError(f"Example {row.get('id', '<unknown>')} has an empty response.")
    response_ids = response_ids[:block_size]
    prompt_capacity = block_size + 1 - len(response_ids)
    prompt_ids = prompt_ids[-max(1, prompt_capacity):]
    sequence = prompt_ids + response_ids
    input_ids = sequence[:-1]
    target_ids = [-100] * max(0, len(prompt_ids) - 1) + response_ids
    if len(input_ids) < 2 or not any(token != -100 for token in target_ids[1:]):
        raise ValueError(f"Example {row.get('id', '<unknown>')} has no response tokens available for loss.")
    return input_ids, target_ids


def load_examples(path, tokenizer, block_size):
    source = Path(path)
    if not source.is_file():
        raise SystemExit(f"Instruction data file not found: {source}")
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise SystemExit(f"No instruction examples found in {source}")
    return [encode_example(row, tokenizer, block_size) for row in rows]


def collate_examples(examples, block_size, device):
    if not examples:
        raise ValueError("Cannot create a batch from zero examples.")
    xs, ys = [], []
    for ids, labels in examples:
        if len(ids) != len(labels) or not ids or len(ids) > block_size:
            raise ValueError("Each encoded example must have matching, non-empty sequences within block_size.")
        padding = block_size - len(ids)
        xs.append(ids + [tokenizer_pad_id()] * padding)
        ys.append(labels + [-100] * padding)
    return torch.tensor(xs, dtype=torch.long, device=device), torch.tensor(ys, dtype=torch.long, device=device)


def tokenizer_pad_id():
    return UnicodeTokenizer.PAD_ID


def make_batch(examples, batch_size, block_size, device):
    selected = random.sample(examples, k=batch_size) if batch_size <= len(examples) else random.choices(examples, k=batch_size)
    return collate_examples(selected, block_size, device)


def load_initial_model(config, device, checkpoint_path):
    path = Path(checkpoint_path)
    if not path.is_file():
        raise SystemExit(f"Pretrained checkpoint not found: {path}")
    saved = torch.load(path, map_location=device, weights_only=True)
    if "tokenizer" not in saved:
        raise SystemExit("Pretrained checkpoint has no Unicode tokenizer. Run the new pretraining stage first.")
    saved_config = ModelConfig.from_dict(saved["config"])
    if saved_config.to_dict() != config.to_dict():
        raise SystemExit("Pretrained checkpoint config does not match this run.")
    model = YukkLanguageModel(config).to(device)
    model.load_state_dict(saved["model"], strict=True)
    tokenizer = UnicodeTokenizer.from_dict(saved["tokenizer"])
    if tokenizer.vocab_size != config.vocab_size:
        raise SystemExit("Pretrained checkpoint tokenizer vocabulary does not match model config.")
    print(f"Initialized from pretrained checkpoint: {path}")
    return model, tokenizer


@torch.no_grad()
def evaluate(model, examples, args, device):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for start in range(0, len(examples), args.batch_size):
        batch_examples = examples[start:start + args.batch_size]
        x, y = collate_examples(batch_examples, model.config.block_size, device)
        token_count = int((y != -100).sum().item())
        if token_count == 0:
            raise ValueError("Validation batch contains no response tokens.")
        _, loss = model(x, y)
        if not torch.isfinite(loss):
            raise RuntimeError("Evaluation produced a non-finite loss.")
        total_loss += loss.item() * token_count
        total_tokens += token_count
    model.train()
    return total_loss / total_tokens


def main():
    parser = argparse.ArgumentParser(description="Response-only SFT for YUKK AI.")
    parser.add_argument("--train-data", default="data/instructions_processed/train.jsonl")
    parser.add_argument("--validation-data", default="data/instructions_processed/validation.jsonl")
    parser.add_argument("--pretrained-checkpoint", default="checkpoints/latest.pt")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--eval-interval", type=int, default=25)
    parser.add_argument("--early-stopping-patience", type=int, default=6)
    parser.add_argument("--min-delta", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", default="checkpoints/yukk_sft.pt")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.eval_interval, args.early_stopping_patience) < 1 or args.min_delta < 0:
        raise SystemExit("steps, batch-size, eval-interval and patience must be positive; min-delta must be non-negative.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    saved = torch.load(args.pretrained_checkpoint, map_location=device, weights_only=True)
    config = ModelConfig.from_dict(saved["config"])
    tokenizer = UnicodeTokenizer.from_dict(saved["tokenizer"])
    train_data = load_examples(args.train_data, tokenizer, config.block_size)
    val_data = load_examples(args.validation_data, tokenizer, config.block_size)
    train_sha256 = hashlib.sha256(Path(args.train_data).read_bytes()).hexdigest()
    validation_sha256 = hashlib.sha256(Path(args.validation_data).read_bytes()).hexdigest()
    model, tokenizer = load_initial_model(config, device, args.pretrained_checkpoint)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.1)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    model.train()
    final_train_loss, best_val_loss = None, float("inf")
    evaluations_without_improvement = 0
    best_step = 0
    best_path = Path(args.checkpoint).with_name(Path(args.checkpoint).stem + "_best.pt")
    for step in range(1, args.steps + 1):
        x, y = make_batch(train_data, args.batch_size, config.block_size, device)
        _, loss = model(x, y)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss; stopping.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        final_train_loss = loss.item()
        if step == 1 or step % args.eval_interval == 0 or step == args.steps:
            val_loss = evaluate(model, val_data, args, device)
            print(f"step {step}/{args.steps} | train_loss {final_train_loss:.4f} | val_loss {val_loss:.4f} | device {device}")
            scheduler.step(val_loss)
            if val_loss < best_val_loss - args.min_delta:
                best_val_loss = val_loss
                best_step = step
                evaluations_without_improvement = 0
                best_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"model": model.state_dict(), "config": config.to_dict(),
                    "tokenizer": tokenizer.to_dict(), "training": {
                    "method": "response_only_sft", "steps": step, "seed": args.seed,
                    "tokenizer": tokenizer.to_dict()["type"],
                    "learning_rate": args.learning_rate, "final_train_loss": final_train_loss,
                    "final_validation_loss": val_loss, "best_validation_loss": best_val_loss,
                    "best_step": best_step, "initialized_from": args.pretrained_checkpoint,
                    "early_stopping_patience": args.early_stopping_patience, "min_delta": args.min_delta,
                    "train_examples": len(train_data), "validation_examples": len(val_data),
                    "data_sha256": {"train": train_sha256, "validation": validation_sha256},
                }}, best_path)
                print(f"New best SFT checkpoint: {best_path}")
            else:
                evaluations_without_improvement += 1
                print(f"No validation improvement: {evaluations_without_improvement}/{args.early_stopping_patience} | lr {optimizer.param_groups[0]['lr']:.2e}")
                if evaluations_without_improvement >= args.early_stopping_patience:
                    print(f"Early stopping at step {step}; best step was {best_step}.")
                    break

    destination = Path(args.checkpoint)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not best_path.is_file():
        raise RuntimeError("SFT did not produce a best checkpoint.")
    best_saved = torch.load(best_path, map_location=device, weights_only=True)
    best_saved.setdefault("training", {}).update({
        "requested_steps": args.steps,
        "completed_steps": step,
        "best_step": best_step,
        "best_validation_loss": best_val_loss,
        "early_stopped": step < args.steps,
        "train_examples": len(train_data),
        "validation_examples": len(val_data),
        "data_sha256": {"train": train_sha256, "validation": validation_sha256},
    })
    torch.save(best_saved, destination)
    print(f"Saved best-validation SFT checkpoint: {destination}")
    print(f"Best validation loss: {best_val_loss:.4f} | checkpoint: {best_path}")


if __name__ == "__main__":
    main()
