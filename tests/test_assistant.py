import json
import pytest
from yukk_ai.assistant import RetrievalKnowledge, YukkAssistant

def test_retrieval_answers_matching_english_question(tmp_path):
    source=tmp_path/"instructions.jsonl"
    source.write_text(json.dumps({"id":"x1","language":"english","instruction":"What is renewable energy?","response":"Energy from naturally replenishing sources."})+"\n",encoding="utf-8")
    result=RetrievalKnowledge(source).answer("Explain renewable energy","english")
    assert result["answer"]=="Energy from naturally replenishing sources."
    assert result["source"]=="x1" and result["mode"]=="retrieval"

def test_retrieval_supports_khmer_and_safe_fallback(tmp_path):
    source=tmp_path/"instructions.jsonl"
    source.write_text(json.dumps({"id":"k1","language":"khmer","instruction":"តើចំណេញដុលគឺជាអ្វី?","response":"ចំណេញដុលគឺតម្លៃលក់ដកថ្លៃដើម។"},ensure_ascii=False)+"\n",encoding="utf-8")
    knowledge=RetrievalKnowledge(source)
    assert knowledge.answer("ចំណេញដុល","khmer")["source"]=="k1"
    assert knowledge.answer("zzzz unrelated","english")["mode"]=="safe_fallback"

def test_chat_rejects_empty_and_invalid_language(tmp_path):
    assistant=YukkAssistant(checkpoint=tmp_path/"missing.pt",instructions=tmp_path/"none.jsonl")
    with pytest.raises(ValueError): assistant.chat("  ")
    with pytest.raises(ValueError): assistant.chat("hello","french")

def test_health_never_claims_untrained_checkpoint_is_ready(tmp_path):
    assistant=YukkAssistant(checkpoint=tmp_path/"missing.pt",instructions=tmp_path/"none.jsonl")
    health=assistant.health()
    assert health["model_ready"] is False
    assert health["model_type"]=="retrieval_preview"


def test_checkpoint_is_not_enabled_without_explicit_quality_opt_in(tmp_path, monkeypatch):
    source=tmp_path/"instructions.jsonl"
    source.write_text(json.dumps({"id":"safe1","language":"english","instruction":"hello","response":"Hello from reviewed retrieval."})+"\n",encoding="utf-8")
    checkpoint=tmp_path/"checkpoint.pt"
    checkpoint.write_bytes(b"placeholder-not-loaded")
    monkeypatch.delenv("YUKK_ENABLE_GENERATIVE_MODEL", raising=False)
    assistant=YukkAssistant(checkpoint=checkpoint,instructions=source)
    health=assistant.health()
    assert health["model_available"] is True
    assert health["model_ready"] is False
    assert health["generative_enabled"] is False
    result=assistant.chat("hello","english")
    assert result["mode"] == "retrieval"
    assert result["model_ready"] is False
