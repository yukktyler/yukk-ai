import argparse
import torch

from yukk_ai.config import ModelConfig
from yukk_ai.model import YukkLanguageModel
from yukk_ai.tokenizer import UnicodeTokenizer


def main():
    parser = argparse.ArgumentParser(description="Generate text with a Unicode-token YUKK AI checkpoint.")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--checkpoint", default="checkpoints/yukk_sft_best.pt")
    parser.add_argument("--tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()
    if args.tokens < 1 or args.temperature < 0:
        raise SystemExit("tokens must be positive and temperature non-negative.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    saved = torch.load(args.checkpoint, map_location=device, weights_only=True)
    config = ModelConfig.from_dict(saved["config"])
    tokenizer = UnicodeTokenizer.from_dict(saved["tokenizer"])
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("Checkpoint tokenizer vocabulary does not match model config.")
    recorded_tokenizer = saved.get("training", {}).get("tokenizer")
    actual_tokenizer = tokenizer.to_dict()["type"]
    if recorded_tokenizer is not None and recorded_tokenizer != actual_tokenizer:
        raise ValueError(
            "Checkpoint tokenizer metadata does not match the serialized tokenizer "
            f"({recorded_tokenizer!r} != {actual_tokenizer!r})."
        )
    model = YukkLanguageModel(config).to(device)
    model.load_state_dict(saved["model"], strict=True)
    model.eval()
    prompt_ids = tokenizer.encode(args.prompt)[-config.block_size:] or [32]
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    output = model.generate(input_ids, max_new_tokens=args.tokens, temperature=args.temperature,
                            eos_id=tokenizer.eos_id)
    print(tokenizer.decode(output[0, len(prompt_ids):].tolist()))


if __name__ == "__main__":
    main()
