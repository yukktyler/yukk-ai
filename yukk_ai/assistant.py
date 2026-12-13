"""Safe bilingual assistant runtime: retrieval by default, opt-in Unicode-token model."""
from __future__ import annotations
import json, math, os, re
from pathlib import Path
from typing import Any

def _terms(text: str) -> set[str]:
    normalized = text.casefold()
    terms = set(re.findall(r"[a-z0-9]+", normalized))
    compact = re.sub(r"\s+", "", normalized)
    terms.update(compact[i:i+2] for i in range(max(0, len(compact)-1)))
    return terms


class RetrievalKnowledge:
    def __init__(self, path: str | Path):
        self.rows = []
        source = Path(path)
        if source.is_file():
            for line in source.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    if row.get("language") in {"khmer", "english"}:
                        self.rows.append(row)

    def answer(self, message: str, language: str | None = None) -> dict[str, Any]:
        query = _terms(message)
        candidates = []
        for row in self.rows:
            if language and row.get("language") != language:
                continue
            terms = _terms(row.get("instruction", ""))
            score = len(query & terms) / math.sqrt(max(1, len(query | terms)))
            candidates.append((score, row))
        candidates.sort(key=lambda x: x[0], reverse=True)
        if not candidates or candidates[0][0] < 0.12:
            answer = "ខ្ញុំមិនទាន់មានព័ត៌មានគ្រប់គ្រាន់ដើម្បីឆ្លើយបានត្រឹមត្រូវទេ។ សូមផ្តល់បរិបទបន្ថែម។" if language == "khmer" else "I don't have enough verified information to answer that reliably yet. Please add more context."
            return {"answer": answer, "mode": "safe_fallback", "confidence": 0.0, "source": None}
        score, row = candidates[0]
        return {"answer": row["response"], "mode": "retrieval", "confidence": round(min(1.0, score), 3), "source": row.get("id")}


class YukkAssistant:
    def __init__(self, checkpoint: str | Path | None = None, instructions: str | Path = "data/instructions.jsonl"):
        self.knowledge = RetrievalKnowledge(instructions)
        self.checkpoint_path = Path(checkpoint or os.getenv("YUKK_CHECKPOINT", "checkpoints/yukk_sft_best.pt"))
        self.model = None
        self.config = None
        self.tokenizer = None
        self.device = "cpu"
        self.model_error = None
        self.generative_enabled = os.getenv("YUKK_ENABLE_GENERATIVE_MODEL", "").strip().lower() in {"1", "true", "yes"}
        if self.checkpoint_path.is_file() and self.generative_enabled:
            self._load_model()

    def _load_model(self):
        try:
            import torch
            from .config import ModelConfig
            from .model import YukkLanguageModel
            from .tokenizer import UnicodeTokenizer
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            saved = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)
            self.config = ModelConfig.from_dict(saved["config"])
            self.tokenizer = UnicodeTokenizer.from_dict(saved["tokenizer"])
            if self.tokenizer.vocab_size != self.config.vocab_size:
                raise ValueError("Checkpoint tokenizer vocabulary does not match model config.")
            self.model = YukkLanguageModel(self.config).to(self.device)
            self.model.load_state_dict(saved["model"], strict=True)
            self.model.eval()
        except Exception as exc:
            self.model = None
            self.model_error = str(exc)

    def health(self):
        ready = self.model is not None
        available = self.checkpoint_path.is_file()
        return {"ok": True, "name": "YUKK AI", "model_ready": ready, "model_available": available,
                "generative_enabled": self.generative_enabled,
                "model_type": "yukk_transformer" if ready else "retrieval_preview",
                "checkpoint": str(self.checkpoint_path) if ready else None, "device": self.device,
                "knowledge_examples": len(self.knowledge.rows),
                "warning": None if ready else ("A checkpoint exists but generative inference is disabled pending benchmark improvement." if available else "No trained checkpoint is installed; responses use retrieval, not generative model inference.")}

    def chat(self, message: str, language: str | None = None, max_new_tokens: int = 100):
        message = message.strip()
        if not message:
            raise ValueError("Message cannot be empty.")
        if len(message) > 4000:
            raise ValueError("Message is too long (maximum 4000 characters).")
        if language not in {None, "khmer", "english"}:
            raise ValueError("language must be khmer, english, or omitted.")
        if self.model is None:
            result = self.knowledge.answer(message, language)
            result.update({"model_ready": False, "notice": "Retrieval preview only. Generative inference remains disabled until a new model passes stronger bilingual evaluation."})
            return result
        import torch
        prompt = f"### Instruction ({language or 'english'})\n{message}\n### Response\n"
        ids = self.tokenizer.encode(prompt)[-self.config.block_size:]
        input_ids = torch.tensor([ids or [32]], dtype=torch.long, device=self.device)
        with torch.no_grad():
            output = self.model.generate(input_ids, max_new_tokens=max(1, min(int(max_new_tokens), 256)),
                                          temperature=0.0, eos_id=self.tokenizer.eos_id)
        answer = self.tokenizer.decode(output[0, len(input_ids[0]):].tolist()).strip()
        return {"answer": answer or "I cannot produce an answer yet.", "mode": "generative",
                "model_ready": True, "confidence": None, "source": None}
