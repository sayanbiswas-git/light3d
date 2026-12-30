"""Light3D — Lightweight native desktop launcher.

Uses `pywebview` (Edge WebView2 on Windows 11, ~5 MB RAM overhead vs Electron's ~300 MB).
Falls back cleanly to `--web` mode (system browser or headless local server).
"""

from __future__ import annotations

import argparse
import socket
import sys
import threading
import time
import urllib.request
import webbrowser

import uvicorn

from backend.server import app


def _find_free_port(host: str = "127.0.0.1", preferred: int = 7860) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, preferred))
            return preferred
        except OSError:
            sock.bind((host, 0))
            return int(sock.getsockname()[1])


def _wait_for_server(url: str, timeout: float = 12.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/api/health", timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.15)
    return False


class _NullStream:
    """Safe no-op stream for windowed executables (PyInstaller console=False / pythonw.exe)."""

    encoding = "utf-8"

    def write(self, _data: str) -> int:
        return 0

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return False


def _ensure_stdio() -> None:
    if sys.stdout is None:
        sys.stdout = _NullStream()  # type: ignore[assignment]
    if sys.stderr is None:
        sys.stderr = _NullStream()  # type: ignore[assignment]


def main() -> int:
    _ensure_stdio()

    if len(sys.argv) >= 2 and sys.argv[1] == "--triplane-worker":
        sys.argv = [sys.argv[0], *sys.argv[2:]]
        from backend.engines.triplane_worker import main as worker_main

        return worker_main()

    parser = argparse.ArgumentParser(description="Light3D — Lightweight Local Image-to-3D Studio")
    parser.add_argument("--web", action="store_true", help="Run in browser/server mode instead of native desktop window.")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser in --web mode.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=0, help="Port number (0 = auto free port).")
    args = parser.parse_args()

    port = args.port if args.port > 0 else _find_free_port(args.host)
    url = f"http://{args.host}:{port}"

    config = uvicorn.Config(
        app,
        host=args.host,
        port=port,
        log_level="warning",
        access_log=False,
        log_config=None,
        use_colors=False,
    )
    server = uvicorn.Server(config)
    server_thread = threading.Thread(target=server.run, daemon=True)
    server_thread.start()

    if not _wait_for_server(url):
        print(f"[Light3D] Failed to start local server on {url}", file=sys.stderr)
        return 1

    print(f"[Light3D] Studio running locally at {url}")

    use_webview = not args.web
    if use_webview:
        try:
            import webview

            webview.create_window(
                title="Light3D — Local Image-to-3D Studio",
                url=url,
                width=1360,
                height=860,
                min_size=(1024, 680),
                background_color="#131517",
            )
            webview.start(debug=False)
            server.should_exit = True
            return 0
        except ImportError:
            print("[Light3D] pywebview not installed — falling back to browser mode (pip install pywebview for native window).")
        except Exception as exc:
            print(f"[Light3D] Could not open native window ({exc}) — falling back to browser mode.")

    if not args.no_browser:
        webbrowser.open(url)

    try:
        while server_thread.is_alive():
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.should_exit = True
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
