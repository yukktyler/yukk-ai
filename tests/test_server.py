from pathlib import Path

from yukk_ai.server import ROOT, static_asset


def test_local_server_serves_pwa_and_offline_dataset_assets():
    for route in ("/", "/index.html", "/sw.js", "/manifest.webmanifest", "/icon.svg", "/data/instructions.jsonl"):
        asset = static_asset(route)
        assert asset is not None
        path, content_type = asset
        assert path.is_file()
        assert content_type


def test_local_server_does_not_serve_arbitrary_paths():
    assert static_asset("/../../README.md") is None
    assert static_asset("/.env") is None
    assert static_asset("/api/chat") is None
