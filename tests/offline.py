"""浏览器验收专用。禁止后端连接外网，并在独立进程检查已删除原文。"""
import sys


def local_only(event, args):
    if event in ("socket.connect", "socket.getaddrinfo"):
        host = args[1][0] if event == "socket.connect" else args[0]
        if host not in ("127.0.0.1", "::1", "localhost", None):
            print("External connection blocked", host, file=sys.stderr)
            raise OSError("offline test")


sys.addaudithook(local_only)
from promptcraft.paths import LOCAL
from promptcraft.storage.store import Store

if __name__ == "__main__":
    if "verify" in sys.argv:
        store = Store(LOCAL/"promptcraft.sqlite3")
        assert not store.history()
        assert not store.history(training=True)
        assert sum(row["confirmed"] for row in store.metrics()) == 1
        for path in LOCAL.rglob("*"):
            if path.is_file():
                for marker in ("哑光黑保温杯", "雪花香水", "成片交付稿", "关于迁移学习"):
                    assert marker.encode() not in path.read_bytes(), path.name
        print("Privacy checks OK")
    else:
        from promptcraft.ui.server import launch
        launch(7871)
