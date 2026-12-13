import argparse
from pathlib import Path

import torch

from yukk_ai.config import ModelConfig
from yukk_ai.model import YukkLanguageModel
from yukk_ai.tokenizer import ByteTokenizer


def main():
    parser = argparse.ArgumentParser(description="Train YUKK AI from random initialization.")
    parser.add_argument("--data", default="data/train.txt")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(f"Training file not found: {data_path}. Add licensed text data first.")
    tokenizer = ByteTokenizer()
    token_ids = torch.tensor(tokenizer.encode(data_path.read_text(encoding="utf-8")), dtype=torch.long)
    config = ModelConfig()
    if len(token_ids) < config.block_size + 2:
        raise SystemExit(f"Need at least {config.block_size + 2} UTF-8 bytes; found {len(token_ids)}.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = YukkLanguageModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    def batch():
        starts = torch.randint(0, len(token_ids) - config.block_size - 1, (args.batch_size,))
        x = torch.stack([token_ids[i:i + config.block_size] for i in starts]).to(device)
        y = torch.stack([token_ids[i + 1:i + config.block_size + 1] for i in starts]).to(device)
        return x, y

    model.train()
    for step in range(1, args.steps + 1):
        x, y = batch()
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % args.eval_interval == 0:
            print(f"step {step}/{args.steps} | loss {loss.item():.4f} | device {device}")

    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = checkpoint_dir / "latest.pt"
    torch.save({"model": model.state_dict(), "config": config.to_dict()}, checkpoint)
    print(f"Saved checkpoint: {checkpoint}")


if __name__ == "__main__":
    main()
