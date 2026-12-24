"""Start the local Search Agent web interface."""

import argparse
from importlib.util import find_spec


def main() -> None:
    parser = argparse.ArgumentParser(prog="agent-web", description=__doc__)
    parser.add_argument("--port", type=int, default=8000, help="Local port (default: 8000).")
    parser.add_argument("--reload", action="store_true", help="Restart on Python code changes.")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if find_spec("uvicorn") is None or find_spec("fastapi") is None:
        parser.error("Install web dependencies with: uv run --extra web --extra search agent-web")

    import uvicorn

    uvicorn.run("agent_app.web.app:app", host="127.0.0.1", port=args.port, reload=args.reload)
