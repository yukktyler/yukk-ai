"""Basic response-only supervised fine-tuning for the starter byte-level model."""
import argparse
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
    # The first response byte is predicted from the final prompt byte.
    input_ids = (prompt_ids + response_ids)[:block_size]
    target_ids = ([-100] * max(0, len(prompt_ids) - 1) + response_ids)[:block_size]
    input_ids = input_ids[:len(target_ids)]
    if len(input_ids) < 2 or not any(token != -100 for token in target_ids[1:]):
        raise ValueError(f"Example {row.get('id', '<unknown>')} is too long or has no response tokens within block_size.")
    return input_ids, target_ids


def load_examples(path, tokenizer, block_size):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise SystemExit(f"No instruction examples found in {path}")
    encoded = [encode_example(row, tokenizer, block_size) for row in rows]
    return encoded


def make_batch(examples, batch_size, block_size, device):
    selected = random.choices(examples, k=batch_size)
    xs, ys = [], []
    for ids, labels in selected:
        ids = ids[:block_size]
        labels = labels[:block_size]
        padding = block_size - len(ids)
        xs.append(ids + [0] * padding)
        ys.append(labels + [-100] * padding)
    return torch.tensor(xs, dtype=torch.long, device=device), torch.tensor(ys, dtype=torch.long, device=device)


@torch.no_grad()
def evaluate(model, examples, args, device):
    model.eval()
    losses = []
    for _ in range(args.eval_batches):
        x, y = make_batch(examples, args.batch_size, model.config.block_size, device)
        _, loss = model(x, y)
        if torch.isfinite(loss):
            losses.append(loss.item())
    model.train()
    if not losses:
        raise RuntimeError("Evaluation produced no finite losses.")
    return sum(losses) / len(losses)


def main():
    parser = argparse.ArgumentParser(description="Response-only SFT for YUKK AI.")
    parser.add_argument("--train-data", default="data/instructions_processed/train.jsonl")
    parser.add_argument("--validation-data", default="data/instructions_processed/validation.jsonl")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--eval-interval", type=int, default=50)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", default="checkpoints/yukk_sft.pt")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.eval_interval, args.eval_batches) < 1:
        raise SystemExit("steps, batch-size, eval-interval and eval-batches must be positive.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    tokenizer = ByteTokenizer()
    config = ModelConfig()
    train_data = load_examples(args.train_data, tokenizer, config.block_size)
    val_data = load_examples(args.validation_data, tokenizer, config.block_size)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = YukkLanguageModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    model.train()
    for step in range(1, args.steps + 1):
        x, y = make_batch(train_data, args.batch_size, config.block_size, device)
        _, loss = model(x, y)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss; stopping.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % args.eval_interval == 0 or step == args.steps:
            val_loss = evaluate(model, val_data, args, device)
            print(f"step {step}/{args.steps} | train_loss {loss.item():.4f} | val_loss {val_loss:.4f} | device {device}")
    destination = Path(args.checkpoint)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "config": config.to_dict(),
        "training": {"method": "response_only_sft", "steps": args.steps, "seed": args.seed,
                     "learning_rate": args.learning_rate, "final_validation_loss": val_loss},
    }, destination)
    print(f"Saved SFT checkpoint: {destination}")


if __name__ == "__main__":
    main()
