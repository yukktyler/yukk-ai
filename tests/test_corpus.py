from yukk_ai.corpus import inspect_corpus, validate_corpus


def test_inspect_corpus_reports_duplicates_and_hash(tmp_path):
    source = tmp_path / "train.txt"
    source.write_text("hello\nworld\nhello\n", encoding="utf-8")
    report = inspect_corpus(source)
    assert report.nonempty_lines == 3
    assert report.duplicate_nonempty_lines == 1
    assert len(report.sha256) == 64


def test_validate_corpus_flags_too_small_and_duplicates(tmp_path):
    source = tmp_path / "train.txt"
    source.write_text("same\nsame\n", encoding="utf-8")
    issues = validate_corpus(inspect_corpus(source), minimum_bytes=100)
    assert len(issues) == 2


def test_valid_corpus_has_no_issues(tmp_path):
    source = tmp_path / "train.txt"
    source.write_text("Khmer text សួស្តី with additional corpus content\nEnglish sentence one contains enough words for validation\nEnglish sentence two adds more unique training text\nAnother Khmer line with extra words to exceed the minimum byte threshold\n", encoding="utf-8")
    assert validate_corpus(inspect_corpus(source), minimum_bytes=100) == []
