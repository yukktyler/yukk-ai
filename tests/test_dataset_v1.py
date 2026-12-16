from pathlib import Path

from yukk_ai.dataset import load_documents, prepare_dataset, split_documents
from yukk_ai.instructions import load_instruction_examples, prepare_instructions
from evaluate_benchmark import load_cases


ROOT = Path(__file__).resolve().parents[1]


def test_committed_v1_corpus_is_bilingual_and_splittable(tmp_path):
    manifest = ROOT / "data" / "manifest.json"
    documents = load_documents(manifest)
    assert len(documents) == 8
    train, validation = split_documents(documents, seed=42)
    assert {item.language for item in train} == {"khmer", "english"}
    assert {item.language for item in validation} == {"khmer", "english"}
    assert all(len(item.text.encode("utf-8")) > 260 for item in documents)
    report = prepare_dataset(manifest, tmp_path / "processed", seed=42)
    assert report["train"]["documents"] == 4
    assert report["validation"]["documents"] == 4
    assert report["split_method"] == "global_source_group"
    assert report["source_group_overlap_count"] == 0
    assert report["actual_validation_ratio"] == 0.5
    assert report["train"]["source_groups"] == 1
    assert report["validation"]["source_groups"] == 1
    assert report["train"]["by_language"] == {"english": 2, "khmer": 2}
    assert report["validation"]["by_language"] == {"english": 2, "khmer": 2}
    assert (tmp_path / "processed" / "dataset_report.json").is_file()


def test_committed_v1_instruction_dataset_is_bilingual_and_splittable(tmp_path):
    source = ROOT / "data" / "instructions.jsonl"
    examples = load_instruction_examples(source)
    assert len(examples) == 56
    assert sum(row["language"] == "khmer" for row in examples) == 28
    assert sum(row["language"] == "english" for row in examples) == 28
    report = prepare_instructions(source, tmp_path / "instructions", seed=42)
    assert report["train_by_language"] == {"english": 20, "khmer": 20}
    assert report["validation_by_language"] == {"english": 8, "khmer": 8}
    assert report["split_method"] == "source_group"
    assert report["actual_validation_ratio"] == 16 / 56
    assert set(report["train_sources"]).isdisjoint(report["validation_sources"])


def test_committed_v1_benchmark_has_unique_bilingual_cases():
    cases = load_cases(ROOT / "data" / "benchmark.jsonl")
    assert len(cases) == 28
    assert {row["language"] for row in cases} == {"khmer", "english"}
