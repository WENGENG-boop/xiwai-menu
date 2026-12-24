"""西外菜单: 网页 + 自动更新。

    python server.py                  打开 http://127.0.0.1:8765 , 每 2 小时自动查一次官网
    python server.py --once --pages 3 只更新数据然后退出 (给定时任务用; 翻 3 页历史)
    python server.py --host 0.0.0.0   让同一局域网里的手机也能看
"""
import argparse
import functools
import os
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
from menu.update import update  # noqa: E402

SITE = Path(__file__).resolve().parent / "site"


def log(*a):
    print(time.strftime("%m-%d %H:%M:%S"), *a, flush=True)


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        if not self.path.startswith("/posters/"):
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def list_directory(self, path):
        self.send_error(404)

    def log_message(self, *a):
        pass


def watch(pages, hours):
    while True:
        try:
            failed = update(pages, log)[1]
        except Exception as e:                           # 网络不通时网页照常显示旧数据
            log("官网暂时连不上:", type(e).__name__, e)
            failed = 1
        time.sleep(1800 if failed else hours * 3600)     # 有失败就半小时后再试


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--pages", type=int, default=1)
    p.add_argument("--hours", type=float, default=2)
    p.add_argument("--once", action="store_true")
    a = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf8", errors="replace")
    if a.once:
        sys.exit(1 if update(a.pages, log)[1] else 0)
    srv = ThreadingHTTPServer((a.host, a.port), functools.partial(Handler, directory=str(SITE)))
    threading.Thread(target=watch, args=(a.pages, a.hours), daemon=True).start()
    log(f"http://{'127.0.0.1' if a.host == '0.0.0.0' else a.host}:{a.port}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
