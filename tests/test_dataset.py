import json

import pytest

from yukk_ai.dataset import load_documents, prepare_dataset, split_documents


def make_manifest(root, docs):
    manifest = root / "data" / "manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({"documents": docs}), encoding="utf-8")
    return manifest


def test_prepare_dataset_splits_documents_by_language(tmp_path):
    root = tmp_path
    docs = []
    for language, prefix, samples in (
        ("khmer", "kh", ["ខ្មែរ មួយ", "ខ្មែរ ពីរ"]),
        ("english", "en", ["English one", "English two"]),
    ):
        for index, sample in enumerate(samples):
            relative = f"data/raw/{language}/{prefix}{index}.txt"
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(sample, encoding="utf-8")
            docs.append({
                "path": relative,
                "language": language,
                "license": "CC0-1.0",
                "source": f"original test fixture {index}",
                "permission_confirmed": True,
            })
    manifest = make_manifest(root, docs)
    report = prepare_dataset(manifest, root / "data/processed", seed=7)
    assert report["split_method"] == "global_source_group"
    assert report["train"]["by_language"] == {"english": 1, "khmer": 1}
    assert report["validation"]["by_language"] == {"english": 1, "khmer": 1}
    assert report["source_group_overlap_count"] == 0
    assert report["actual_validation_ratio"] == 0.5
    train = (root / "data/processed/train.txt").read_text(encoding="utf-8")
    val = (root / "data/processed/validation.txt").read_text(encoding="utf-8")
    assert not any(line and line in val for line in train.splitlines())

    train_khmer = (root / "data/processed/train-khmer.txt").read_text(encoding="utf-8")
    train_english = (root / "data/processed/train-english.txt").read_text(encoding="utf-8")
    val_khmer = (root / "data/processed/validation-khmer.txt").read_text(encoding="utf-8")
    val_english = (root / "data/processed/validation-english.txt").read_text(encoding="utf-8")
    assert "ខ្មែរ" in train_khmer and "English" not in train_khmer
    assert "English" in train_english and "ខ្មែរ" not in train_english
    assert "ខ្មែរ" in val_khmer and "English" not in val_khmer
    assert "English" in val_english and "ខ្មែរ" not in val_english


def test_permission_must_be_explicitly_confirmed(tmp_path):
    relative = "data/raw/english/a.txt"
    target = tmp_path / relative
    target.parent.mkdir(parents=True)
    target.write_text("sample text", encoding="utf-8")
    manifest = make_manifest(tmp_path, [{
        "path": relative, "language": "english", "license": "CC0-1.0",
        "source": "source", "permission_confirmed": False
    }])
    with pytest.raises(ValueError, match="Permission must be explicitly confirmed"):
        load_documents(manifest)


def test_duplicate_documents_are_removed(tmp_path):
    docs = []
    for language, names in (("khmer", ["a", "b"]), ("english", ["c", "d"])):
        for name in names:
            relative = f"data/raw/{language}/{name}.txt"
            target = tmp_path / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("same text" if name in ("a", "b") else name, encoding="utf-8")
            docs.append({
                "path": relative, "language": language, "license": "CC0-1.0",
                "source": "test source", "permission_confirmed": True
            })
    manifest = make_manifest(tmp_path, docs)
    loaded = load_documents(manifest)
    assert len(loaded) == 3


def test_split_requires_both_languages(tmp_path):
    from yukk_ai.dataset import PreparedDocument
    docs = [
        PreparedDocument("a", "english", "a", "1", "english source A", "CC0"),
        PreparedDocument("b", "english", "b", "2", "english source B", "CC0"),
    ]
    with pytest.raises(ValueError, match="khmer"):
        split_documents(docs)

def test_manifest_rejects_non_string_language_and_placeholder_metadata(tmp_path):
    relative = "data/raw/english/a.txt"
    target = tmp_path / relative
    target.parent.mkdir(parents=True)
    target.write_text("sample text", encoding="utf-8")
    docs = [{
        "path": relative, "language": ["english"], "license": "CC0-1.0",
        "source": "real source", "permission_confirmed": True
    }]
    manifest = make_manifest(tmp_path, docs)
    with pytest.raises(ValueError, match="language must be"):
        load_documents(manifest)
    docs[0]["language"] = "english"
    docs[0]["license"] = "REPLACE_WITH_VERIFIED_LICENSE_OR_PERMISSION_BASIS"
    manifest = make_manifest(tmp_path, docs)
    with pytest.raises(ValueError, match="non-placeholder"):
        load_documents(manifest)



def test_split_keeps_each_source_group_entirely_in_one_split():
    from yukk_ai.dataset import PreparedDocument

    docs = []
    for language in ("khmer", "english"):
        for source_index in range(2):
            for document_index in range(2):
                docs.append(PreparedDocument(
                    path=f"{language}/{source_index}/{document_index}.txt",
                    language=language,
                    text=f"{language} source {source_index} document {document_index}",
                    sha256=f"{language}-{source_index}-{document_index}",
                    source=f"{language} source group {source_index}",
                    license="CC0-1.0",
                ))
    train, validation = split_documents(docs, validation_ratio=0.25, seed=11)
    train_sources = {doc.source for doc in train}
    validation_sources = {doc.source for doc in validation}
    assert train_sources.isdisjoint(validation_sources)
    assert {doc.language for doc in train} == {"khmer", "english"}
    assert {doc.language for doc in validation} == {"khmer", "english"}


def test_split_rejects_only_one_source_group_per_language():
    from yukk_ai.dataset import PreparedDocument

    docs = [
        PreparedDocument("kh1", "khmer", "ខ្មែរ១", "1", "same khmer source", "CC0"),
        PreparedDocument("kh2", "khmer", "ខ្មែរ២", "2", "same khmer source", "CC0"),
        PreparedDocument("en1", "english", "English 1", "3", "English source A", "CC0"),
        PreparedDocument("en2", "english", "English 2", "4", "English source B", "CC0"),
    ]
    with pytest.raises(ValueError, match="Cannot create source-isolated"):
        split_documents(docs)


def test_same_cross_language_source_never_crosses_splits():
    from yukk_ai.dataset import PreparedDocument

    docs = []
    for source in ("shared source v1", "shared source v2"):
        docs.extend([
            PreparedDocument(f"{source}-kh", "khmer", "សួស្តី", f"{source}-kh", source, "CC0"),
            PreparedDocument(f"{source}-en", "english", "Hello", f"{source}-en", source, "CC0"),
        ])
    train, validation = split_documents(docs, validation_ratio=0.25, seed=5)
    assert {doc.source for doc in train}.isdisjoint({doc.source for doc in validation})
    assert {doc.language for doc in train} == {"khmer", "english"}
    assert {doc.language for doc in validation} == {"khmer", "english"}


def test_split_normalizes_source_group_whitespace_and_case():
    from yukk_ai.dataset import PreparedDocument

    docs = [
        PreparedDocument("kh-a", "khmer", "សួស្តី", "1", "Project Dataset V1", "CC0"),
        PreparedDocument("en-a", "english", "Hello", "2", " project   dataset v1 ", "CC0"),
        PreparedDocument("kh-b", "khmer", "ជំរាបសួរ", "3", "Project Dataset V2", "CC0"),
        PreparedDocument("en-b", "english", "Hi", "4", "project dataset v2", "CC0"),
    ]
    train, validation = split_documents(docs, validation_ratio=0.25, seed=13)
    train_sources = {doc.source.casefold().split()[0] + " " + doc.source.casefold().split()[-1] for doc in train}
    validation_sources = {doc.source.casefold().split()[0] + " " + doc.source.casefold().split()[-1] for doc in validation}
    assert train_sources.isdisjoint(validation_sources)
