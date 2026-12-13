import argparse

import torch

from yukk_ai.config import ModelConfig
from yukk_ai.model import YukkLanguageModel
from yukk_ai.tokenizer import ByteTokenizer


def main():
    parser = argparse.ArgumentParser(description="Generate text with a trained YUKK AI checkpoint.")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--checkpoint", default="checkpoints/latest.pt")
    parser.add_argument("--tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    saved = torch.load(args.checkpoint, map_location=device, weights_only=True)
    config = ModelConfig.from_dict(saved["config"])
    model = YukkLanguageModel(config).to(device)
    model.load_state_dict(saved["model"])
    model.eval()

    tokenizer = ByteTokenizer()
    prompt_ids = tokenizer.encode(args.prompt) or [32]
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    output = model.generate(input_ids, max_new_tokens=args.tokens, temperature=args.temperature)
    print(tokenizer.decode(output[0].tolist()))


if __name__ == "__main__":
    main()
