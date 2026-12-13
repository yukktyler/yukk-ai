"""Minimal dependency-light HTTP server for the YUKK AI local runtime."""
from __future__ import annotations
import json, os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
from .assistant import YukkAssistant

ROOT=Path(__file__).resolve().parents[1]

def make_handler(assistant: YukkAssistant):
    class Handler(BaseHTTPRequestHandler):
        server_version="YUKK-AI/0.1"
        def _json(self,status,payload):
            body=json.dumps(payload,ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type","application/json; charset=utf-8")
            self.send_header("Content-Length",str(len(body)))
            self.send_header("Access-Control-Allow-Origin",os.getenv("YUKK_ALLOWED_ORIGIN","http://localhost:8000"))
            self.send_header("Access-Control-Allow-Headers","Content-Type")
            self.send_header("Access-Control-Allow-Methods","GET, POST, OPTIONS")
            self.end_headers(); self.wfile.write(body)
        def do_OPTIONS(self): self._json(200,{"ok":True})
        def do_GET(self):
            route=urlparse(self.path).path
            if route in {"/api/health","/health"}: return self._json(200,assistant.health())
            target=ROOT/"index.html" if route in {"/","/index.html"} else None
            if target is None or not target.is_file(): return self._json(404,{"error":"Not found"})
            data=target.read_bytes()
            self.send_response(200); self.send_header("Content-Type","text/html; charset=utf-8")
            self.send_header("Content-Length",str(len(data))); self.end_headers(); self.wfile.write(data)
        def do_POST(self):
            if urlparse(self.path).path!="/api/chat": return self._json(404,{"error":"Not found"})
            try:
                length=int(self.headers.get("Content-Length","0"))
                if length<2 or length>16000: return self._json(413,{"error":"Request body must be between 2 and 16000 bytes."})
                payload=json.loads(self.rfile.read(length).decode("utf-8"))
                if not isinstance(payload,dict) or not isinstance(payload.get("message"),str): return self._json(400,{"error":"JSON body must contain a message string."})
                return self._json(200,assistant.chat(payload["message"],payload.get("language"),payload.get("max_new_tokens",100)))
            except (ValueError,UnicodeDecodeError,json.JSONDecodeError) as exc: return self._json(400,{"error":str(exc)})
            except Exception: return self._json(500,{"error":"Internal server error."})
        def log_message(self,fmt,*args):
            if os.getenv("YUKK_ACCESS_LOG","0")=="1": super().log_message(fmt,*args)
    return Handler

def main():
    host=os.getenv("YUKK_HOST","127.0.0.1")
    port=int(os.getenv("PORT",os.getenv("YUKK_PORT","8000")))
    assistant=YukkAssistant()
    print(json.dumps(assistant.health(),ensure_ascii=False))
    ThreadingHTTPServer((host,port),make_handler(assistant)).serve_forever()

if __name__=="__main__": main()
