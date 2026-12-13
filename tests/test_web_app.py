import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_web_app_manifest_is_valid_and_scoped():
    manifest = json.loads((ROOT / "manifest.webmanifest").read_text(encoding="utf-8"))
    assert manifest["name"] == "YUKK AI"
    assert manifest["start_url"] == "./"
    assert manifest["scope"] == "./"
    assert manifest["display"] == "standalone"
    assert manifest["icons"]


def test_service_worker_caches_only_same_origin_get_shell_assets():
    worker = (ROOT / "sw.js").read_text(encoding="utf-8")
    assert 'request.method !== "GET"' in worker
    assert 'url.origin !== self.location.origin' in worker
    assert 'url.pathname.includes("/api/")' in worker
    assert 'self.skipWaiting()' in worker
    assert 'self.clients.claim()' in worker


def test_chat_page_registers_service_worker_and_links_manifest():
    page = (ROOT / "index.html").read_text(encoding="utf-8")
    assert 'rel="manifest" href="manifest.webmanifest"' in page
    assert 'navigator.serviceWorker.register' in page
