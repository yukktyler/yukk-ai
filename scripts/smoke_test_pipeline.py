"""Tiny CPU-only integration smoke test; synthetic data is never production training data."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]


def run(command, env, cwd):
    print("+", " ".join(map(str, command)), flush=True)
    subprocess.run(command, cwd=cwd, env=env, check=True)


def main():
    with tempfile.TemporaryDirectory(prefix="yukk-ai-smoke-") as temporary:
        work = Path(temporary)
        (work / "train.txt").write_text(("YUKK AI Khmer English សួស្តី ល្អ\n" * 20), encoding="utf-8")
        (work / "validation.txt").write_text(("YUKK AI Khmer English សួស្តី ល្អ\n" * 5), encoding="utf-8")
        rows = [
            {"id": "en-train", "language": "english", "instruction": "Say hello", "response": "hello"},
            {"id": "km-train", "language": "khmer", "instruction": "សួស្តី", "response": "ល្អ"},
        ]
        validation = [
            {"id": "en-val", "language": "english", "instruction": "Say hello", "response": "hello"},
            {"id": "km-val", "language": "khmer", "instruction": "សួស្តី", "response": "ល្អ"},
        ]
        for filename, data in (("sft-train.jsonl", rows), ("sft-validation.jsonl", validation)):
            (work / filename).write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in data),
                encoding="utf-8",
            )

        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        checkpoints = work / "checkpoints"
        run([
            sys.executable, str(ROOT / "train.py"),
            "--data", str(work / "train.txt"),
            "--validation-data", str(work / "validation.txt"),
            "--steps", "2", "--batch-size", "2", "--eval-interval", "1",
            "--eval-batches", "1", "--block-size", "8",
            "--n-embd", "16", "--n-head", "4", "--n-layer", "1",
            "--dropout", "0", "--checkpoint-dir", str(checkpoints),
        ], env, ROOT)
        pretrained = checkpoints / "best.pt"
        latest = checkpoints / "latest.pt"
        assert pretrained.is_file() and latest.is_file(), "Pretraining checkpoints are missing"
        import torch
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        assert "scheduler" in saved and "evaluations_without_improvement" in saved, (
            "Pretraining checkpoint is missing scheduler/early-stopping state"
        )
        # Resume once to verify optimizer + plateau scheduler state are restored safely.
        run([
            sys.executable, str(ROOT / "train.py"),
            "--data", str(work / "train.txt"),
            "--validation-data", str(work / "validation.txt"),
            "--steps", "1", "--batch-size", "2", "--eval-interval", "1",
            "--eval-batches", "1", "--block-size", "8",
            "--n-embd", "16", "--n-head", "4", "--n-layer", "1",
            "--dropout", "0", "--checkpoint-dir", str(checkpoints),
            "--resume", str(latest),
        ], env, ROOT)

        sft_checkpoint = checkpoints / "smoke_sft.pt"
        run([
            sys.executable, str(ROOT / "train_sft.py"),
            "--train-data", str(work / "sft-train.jsonl"),
            "--validation-data", str(work / "sft-validation.jsonl"),
            "--pretrained-checkpoint", str(pretrained),
            "--steps", "2", "--batch-size", "2", "--eval-interval", "1",
            "--early-stopping-patience", "2", "--min-delta", "0",
            "--checkpoint", str(sft_checkpoint),
        ], env, ROOT)
        best_sft = checkpoints / "smoke_sft_best.pt"
        assert sft_checkpoint.is_file() and best_sft.is_file(), "SFT checkpoints are missing"

        run([
            sys.executable, str(ROOT / "generate.py"),
            "--checkpoint", str(best_sft), "--prompt", "YUKK", "--tokens", "4",
            "--temperature", "0",
        ], env, ROOT)
        print("YUKK AI end-to-end smoke test passed: pretraining -> checkpoint -> SFT -> generation")


if __name__ == "__main__":
    main()
