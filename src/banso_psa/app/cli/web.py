"""Start the local Banso PSA web interface."""

import argparse
import socket
import threading
import webbrowser
from importlib.util import find_spec

HOST = "127.0.0.1"


def _listening(port: int) -> bool:
    with socket.socket() as sock:
        sock.settimeout(0.2)
        return sock.connect_ex((HOST, port)) == 0


def _open_when_ready(port: int, stopped: threading.Event) -> None:
    for _ in range(150):  # Give startup up to 30 seconds.
        if stopped.wait(0.2):
            return
        if _listening(port):
            webbrowser.open(f"http://{HOST}:{port}/")
            return


def main() -> None:
    parser = argparse.ArgumentParser(prog="agent-web", description=__doc__)
    parser.add_argument("--port", type=int, default=8000, help="Local port (default: 8000).")
    parser.add_argument("--reload", action="store_true", help="Restart on Python code changes.")
    parser.add_argument("--no-open", action="store_true", help="Do not open the browser on startup.")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if find_spec("uvicorn") is None or find_spec("fastapi") is None:
        parser.error("Install web dependencies with: uv run --extra web --extra search agent-web")

    import uvicorn

    stopped = threading.Event()
    # Start once in the CLI, outside reload workers. Ignore an already occupied port.
    if not args.no_open and not _listening(args.port):
        threading.Thread(target=_open_when_ready, args=(args.port, stopped), daemon=True).start()
    try:
        uvicorn.run("banso_psa.app.web.app:app", host=HOST, port=args.port, reload=args.reload)
    finally:
        stopped.set()
