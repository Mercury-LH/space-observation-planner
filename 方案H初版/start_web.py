"""Start the local browser UI, API and one planning worker from this checkout."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
FRONTEND = ROOT / "frontend"
HOST = "127.0.0.1"


def build_frontend():
    npm = shutil.which("npm")
    if not npm:
        raise SystemExit("找不到 npm。请安装 Node.js 22.12 或更高版本后重新打开终端。")
    lock = hashlib.sha256((FRONTEND / "package-lock.json").read_bytes()).hexdigest()
    marker = FRONTEND / "node_modules" / ".obsplan-lock"
    if not marker.is_file() or marker.read_text() != lock or not (marker.parent / ".bin" / "vite").exists():
        subprocess.run([npm, "ci", "--include=dev"], check=True, cwd=FRONTEND)
        marker.write_text(lock)
    subprocess.run([npm, "run", "build"], check=True, cwd=FRONTEND)


async def serve(port: int):
    import uvicorn
    from starlette.staticfiles import StaticFiles
    from obsplan.api import app

    files = StaticFiles(directory=FRONTEND / "dist" / "client", html=True)

    async def website(scope, receive, send):
        # Keep session cookies and API response headers off the static files.
        static = scope["type"] == "http" and not scope["path"].startswith("/api/")
        await (files if static else app)(scope, receive, send)

    server = uvicorn.Server(uvicorn.Config(website, host=HOST, port=port, access_log=False))
    # Give this worker and its computation pool their own group. Uvicorn receives
    # Ctrl+C first, then the whole local pool is stopped together on shutdown.
    worker = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "obsplan.worker", cwd=ROOT, start_new_session=True,
    )
    worker_done = asyncio.create_task(worker.wait())
    try:
        serving = asyncio.create_task(server.serve())
        await asyncio.wait([serving, worker_done], return_when=asyncio.FIRST_COMPLETED)
        if not serving.done() and not server.should_exit:
            server.should_exit = True
            await serving
            raise SystemExit("计算进程已退出，请检查上方日志和重复启动的窗口。")
        await serving
    finally:
        if worker.returncode is None:
            try:
                os.killpg(worker.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            await worker.wait()


def main():
    parser = argparse.ArgumentParser(description="在本机启动观测规划网站与计算服务")
    parser.add_argument("--port", type=int, default=7311)
    args = parser.parse_args()
    if os.name != "posix":
        raise SystemExit("请在 macOS、Linux 或 Windows 的 WSL 终端中运行。")
    if not 1 <= args.port <= 65535:
        parser.error("端口应在 1 至 65535 之间")
    os.chdir(ROOT)
    build_frontend()
    try:
        asyncio.run(serve(args.port))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
