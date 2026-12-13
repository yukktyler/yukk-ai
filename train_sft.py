"""Response-only supervised fine-tuning for YUKK AI."""
import argparse
import hashlib
import json
from pathlib import Path
import random

import torch

from yukk_ai.config import ModelConfig
from yukk_ai.model import YukkLanguageModel
from yukk_ai.tokenizer import ByteTokenizer


def encode_example(row, tokenizer, block_size):
    prefix = f"### Instruction ({row['language']})\n{row['instruction'].strip()}\n### Response\n"
    prompt_ids = tokenizer.encode(prefix)
    response_ids = tokenizer.encode(row["response"].strip() + "\n")
    if not response_ids:
        raise ValueError(f"Example {row.get('id', '<unknown>')} has an empty response.")
    # A causal LM consumes sequence[:-1] and predicts sequence[1:].
    # Keep one prompt byte plus up to block_size response bytes.
    response_ids = response_ids[:block_size]
    prompt_capacity = block_size + 1 - len(response_ids)
    prompt_ids = prompt_ids[-max(1, prompt_capacity):]
    sequence = prompt_ids + response_ids
    input_ids = sequence[:-1]
    # First response byte is predicted from the final prompt byte.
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
    """Pad this exact ordered batch; never sample or duplicate evaluation rows."""
    if not examples:
        raise ValueError("Cannot create a batch from zero examples.")
    xs, ys = [], []
    for ids, labels in examples:
        if len(ids) != len(labels) or not ids or len(ids) > block_size:
            raise ValueError("Each encoded example must have matching, non-empty sequences within block_size.")
        padding = block_size - len(ids)
        xs.append(ids + [0] * padding)
        ys.append(labels + [-100] * padding)
    return (
        torch.tensor(xs, dtype=torch.long, device=device),
        torch.tensor(ys, dtype=torch.long, device=device),
    )


def make_batch(examples, batch_size, block_size, device):
    selected = random.choices(examples, k=batch_size)
    return collate_examples(selected, block_size, device)


def load_initial_model(config, device, checkpoint_path=None):
    model = YukkLanguageModel(config).to(device)
    if checkpoint_path:
        path = Path(checkpoint_path)
        if not path.is_file():
            raise SystemExit(f"Pretrained checkpoint not found: {path}")
        saved = torch.load(path, map_location=device, weights_only=True)
        saved_config = ModelConfig.from_dict(saved["config"])
        if saved_config.to_dict() != config.to_dict():
            raise SystemExit(
                "Pretrained checkpoint config does not match this run. "
                "Use a checkpoint created with the same model configuration."
            )
        model.load_state_dict(saved["model"], strict=True)
        print(f"Initialized from pretrained checkpoint: {path}")
    else:
        print("WARNING: no pretrained checkpoint supplied; SFT starts from random weights.")
    return model


@torch.no_grad()
def evaluate(model, examples, args, device):
    model.eval()
    # Evaluate every validation row exactly once; weight by response-token count.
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
    parser.add_argument("--pretrained-checkpoint", default="checkpoints/latest.pt",
                        help="Base language-model checkpoint. Use an empty string to start from random weights.")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--eval-interval", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", default="checkpoints/yukk_sft.pt")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.eval_interval) < 1:
        raise SystemExit("steps, batch-size and eval-interval must be positive.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    tokenizer = ByteTokenizer()
    config = ModelConfig()
    train_data = load_examples(args.train_data, tokenizer, config.block_size)
    val_data = load_examples(args.validation_data, tokenizer, config.block_size)
    train_sha256 = hashlib.sha256(Path(args.train_data).read_bytes()).hexdigest()
    validation_sha256 = hashlib.sha256(Path(args.validation_data).read_bytes()).hexdigest()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_initial_model(config, device, args.pretrained_checkpoint or None)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    model.train()
    final_train_loss = None
    best_val_loss = float('inf')
    best_path = Path(args.checkpoint).with_name(Path(args.checkpoint).stem + '_best.pt')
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
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"model": model.state_dict(), "config": config.to_dict(), "training": {
                    "method": "response_only_sft", "steps": step, "seed": args.seed,
                    "learning_rate": args.learning_rate, "final_train_loss": final_train_loss,
                    "final_validation_loss": val_loss, "initialized_from": args.pretrained_checkpoint or None,
                    "train_examples": len(train_data), "validation_examples": len(val_data),
                    "data_sha256": {"train": train_sha256, "validation": validation_sha256},
                }}, best_path)
                print(f"New best SFT checkpoint: {best_path}")

    destination = Path(args.checkpoint)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "config": config.to_dict(),
        "training": {
            "method": "response_only_sft",
            "steps": args.steps,
            "seed": args.seed,
            "learning_rate": args.learning_rate,
            "final_train_loss": final_train_loss,
            "final_validation_loss": val_loss,
            "initialized_from": args.pretrained_checkpoint or None,
            "train_examples": len(train_data),
            "validation_examples": len(val_data),
            "data_sha256": {"train": train_sha256, "validation": validation_sha256},
        },
    }, destination)
    print(f"Saved final SFT checkpoint: {destination}")
    print(f"Best validation loss: {best_val_loss:.4f} | checkpoint: {best_path}")


if __name__ == "__main__":
    main()
