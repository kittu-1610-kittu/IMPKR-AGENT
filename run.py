"""Start the IMPKR-AGENT server:  python run.py  ->  http://127.0.0.1:8000

  python run.py                     # CodeLlama-13B-Instruct via Ollama (default)
  python run.py --llm simulated     # offline simulator, for tests / no-model demos
  python run.py --port 8001
  python run.py --no-browser        # do not open the web page automatically

If the port is already in use:
  * by a running IMPKR-AGENT server -> that server is reused (the page is opened), no error;
  * by another program              -> the next free port is used.
"""
import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser

import uvicorn

from backend.config import get_config


def port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def is_impkr(host: str, port: int) -> bool:
    """True if an IMPKR-AGENT server already answers on this port."""
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/api/status", timeout=3) as r:
            return r.status == 200 and isinstance(json.loads(r.read() or b"{}"), dict)
    except Exception:
        return False


def open_page(url: str) -> None:
    """Open the page in Microsoft Edge on Windows (falls back to the default browser)."""
    if sys.platform == "win32":
        try:
            subprocess.Popen(["cmd", "/c", "start", "", "msedge", url], shell=False)
            return
        except Exception:
            pass
    edge = shutil.which("msedge") or shutil.which("microsoft-edge")
    if edge:
        subprocess.Popen([edge, url])
    else:
        webbrowser.open(url)


def open_when_ready(host: str, port: int) -> None:
    for _ in range(120):
        if is_impkr(host, port):
            open_page(f"http://{host}:{port}")
            return
        time.sleep(0.5)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", choices=["ollama", "hf", "auto", "simulated"], default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    if a.llm:
        os.environ["IMPKR_LLM"] = a.llm
    cfg = get_config()
    host = cfg.dget("server.host", "127.0.0.1")
    port = a.port or int(cfg.dget("server.port", 8000))

    if not port_free(host, port):
        if is_impkr(host, port):
            url = f"http://{host}:{port}"
            print(f"IMPKR-AGENT is already running at {url} - reusing it.")
            if not a.no_browser:
                open_page(url)
            sys.exit(0)
        old = port
        while not port_free(host, port) and port < old + 50:
            port += 1
        print(f"Port {old} is used by another program; starting on port {port} instead.")

    print(f"IMPKR-AGENT -> http://{host}:{port}")
    if not a.no_browser:
        threading.Thread(target=open_when_ready, args=(host, port), daemon=True).start()
    uvicorn.run("backend.api.server:app", host=host, port=port, reload=False)
