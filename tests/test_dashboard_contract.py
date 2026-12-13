from pathlib import Path
import re


def test_quality_dashboard_is_read_only_and_uses_committed_jsonl_sources():
    html = Path("dashboard.html").read_text(encoding="utf-8")
    assert 'data/instructions.jsonl' in html
    assert 'data/benchmark.jsonl' in html
    assert 'data/instructions_drafts.jsonl' in html
    assert 'cache:"no-store"' in html
    assert "does not approve records" in html
    assert "localStorage" not in html
    assert "review_status" in html


def test_quality_dashboard_has_one_inline_script_for_ci_syntax_check():
    html = Path("dashboard.html").read_text(encoding="utf-8")
    scripts = re.findall(r"<script(?:\s[^>]*)?>(.*?)</script>", html, re.S | re.I)
    assert len(scripts) == 1
