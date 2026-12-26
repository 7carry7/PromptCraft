import json
import sqlite3
import time
from pathlib import Path
from contextlib import contextmanager
from uuid import uuid4


def now():
    return time.time_ns() // 1_000_000


class Store:
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(exist_ok=True, parents=True)
        with self.db() as con:
            if con.execute("PRAGMA user_version").fetchone()[0] == 0:
                con.executescript(
                    """
                BEGIN;
                CREATE TABLE IF NOT EXISTS sessions (
                  id TEXT PRIMARY KEY, scene TEXT NOT NULL, started INTEGER NOT NULL,
                  history INTEGER NOT NULL, training INTEGER NOT NULL DEFAULT 0,
                  generator TEXT NOT NULL DEFAULT 'B1'
                );
                CREATE TABLE IF NOT EXISTS versions (
                  id TEXT PRIMARY KEY, session TEXT NOT NULL REFERENCES sessions ON DELETE CASCADE,
                  parent TEXT REFERENCES versions ON DELETE CASCADE,
                  created INTEGER NOT NULL, request TEXT, result TEXT, reason TEXT
                );
                CREATE TABLE IF NOT EXISTS copies (
                  id TEXT PRIMARY KEY, version TEXT NOT NULL REFERENCES versions ON DELETE CASCADE,
                  block TEXT, copied INTEGER NOT NULL, confirmed INTEGER,
                  pasted TEXT, reworks INTEGER, feedback TEXT
                );
                CREATE TABLE IF NOT EXISTS edits (
                  version TEXT NOT NULL REFERENCES versions ON DELETE CASCADE,
                  started INTEGER NOT NULL, ended INTEGER NOT NULL
                );
                PRAGMA user_version=1;
                COMMIT;
                """
                )
            if con.execute("PRAGMA user_version").fetchone()[0] == 1:
                con.executescript(
                    """
                BEGIN;
                ALTER TABLE sessions ADD COLUMN active_version TEXT;
                UPDATE sessions SET active_version=(SELECT id FROM versions
                  WHERE session=sessions.id ORDER BY rowid DESC LIMIT 1);
                PRAGMA user_version=2;
                COMMIT;
                """
                )
            con.execute(
                """CREATE TABLE IF NOT EXISTS snapshots(
                session TEXT REFERENCES sessions ON DELETE CASCADE, path TEXT, PRIMARY KEY(session,path))"""
            )
            con.execute(
                """CREATE TABLE IF NOT EXISTS inference(
                version TEXT PRIMARY KEY REFERENCES versions ON DELETE CASCADE, requested TEXT,
                actual TEXT, success INTEGER, trace TEXT)"""
            )

    def register(self, dest, keys):
        with self.db() as con:
            for key in keys:
                con.execute("INSERT INTO snapshots VALUES(?,?)", (key, str(dest.resolve())))

    def invalidate(self, con, key):
        for row in con.execute("SELECT path FROM snapshots WHERE session=?", (key,)):
            dest = Path(row["path"])
            if dest.is_dir():
                (dest / "DISABLED").touch()

    @contextmanager
    def db(self):
        con = sqlite3.connect(self.path)
        con.row_factory = sqlite3.Row
        try:
            con.execute("PRAGMA foreign_keys=ON")
            con.execute("PRAGMA secure_delete=ON")
            with con:
                yield con
        finally:
            con.close()

    def save(self, request, result, parent, started, history, training, reason, intervals, trace=None):
        version = uuid4().hex
        with self.db() as con:
            if parent:
                row = con.execute(
                    """SELECT s.* FROM sessions s JOIN versions v
                                   ON v.session=s.id WHERE v.id=?""",
                    (parent,),
                ).fetchone()
                if not row:
                    raise ValueError("原记录已删除，请重新生成")
                if row["scene"] != request.scene or row["history"] != history:
                    raise ValueError("记录设置发生变化，请先重新生成")
                session = row["id"]
            else:
                session = uuid4().hex
                con.execute(
                    "INSERT INTO sessions(id,scene,started,history,training) VALUES(?,?,?,?,?)",
                    (session, request.scene, started or now(), history, history and training),
                )
            # 旧版本由 parent 关联，避免递归存储整条历史。
            con.execute(
                "INSERT INTO versions VALUES(?,?,?,?,?,?,?)",
                (
                    version,
                    session,
                    parent,
                    now(),
                    request.model_dump_json(exclude={"previous"}) if history else None,
                    result.model_dump_json(by_alias=True) if history else None,
                    reason if history else None,
                ),
            )
            if trace:
                con.execute(
                    "INSERT INTO inference VALUES(?,?,?,?,?)",
                    (
                        version,
                        trace["requested"],
                        trace["actual"],
                        trace["success"],
                        json.dumps(trace, ensure_ascii=False) if history else None,
                    ),
                )
                if not parent:
                    con.execute("UPDATE sessions SET generator=? WHERE id=?", (trace["actual"], session))
            for a, b in intervals:
                if a > b:
                    raise ValueError("编辑起止时间无效")
                con.execute("INSERT INTO edits VALUES(?,?,?)", (version, a, b))
            con.execute("UPDATE sessions SET active_version=? WHERE id=?", (version, session))
        return {"session": session, "version": version}

    def activate(self, session, version):
        with self.db() as con:
            updated = con.execute(
                """UPDATE sessions SET active_version=? WHERE id=?
                                  AND EXISTS(SELECT 1 FROM versions WHERE id=? AND session=?)""",
                (version, session, version, session),
            )
            if not updated.rowcount:
                raise ValueError("记录或版本不存在")

    def copy(self, version, block):
        key = uuid4().hex
        with self.db() as con:
            if not con.execute("SELECT 1 FROM versions WHERE id=?", (version,)).fetchone():
                raise ValueError("版本已删除")
            con.execute(
                "INSERT INTO copies(id,version,block,copied) VALUES(?,?,?,?)",
                (key, version, block, now()),
            )
        return key

    def confirm(self, key, pasted, reworks, feedback):
        with self.db() as con:
            row = con.execute(
                """SELECT history FROM copies c JOIN versions v ON c.version=v.id
                              JOIN sessions s ON v.session=s.id WHERE c.id=?""",
                (key,),
            ).fetchone()
            if not row:
                raise ValueError("请先复制有效版本")
            con.execute(
                """UPDATE copies SET confirmed=coalesce(confirmed,?),pasted=?,reworks=?,
                        feedback=? WHERE id=?""",
                (
                    now(),
                    pasted if row["history"] else None,
                    reworks,
                    feedback if row["history"] else None,
                    key,
                ),
            )

    def history(self, training=False):
        with self.db() as con:
            return [
                dict(row)
                for row in con.execute(
                    """SELECT id, scene, started, training FROM sessions
                    WHERE history=1 AND (?=0 OR training=1) ORDER BY started DESC""",
                    (training,),
                )
            ]

    def record(self, key):
        with self.db() as con:
            session = con.execute("SELECT * FROM sessions WHERE history=1 AND id=?", (key,)).fetchone()
            if not session:
                raise ValueError("历史记录不存在")
            versions = []
            for row in con.execute("SELECT * FROM versions WHERE session=? ORDER BY rowid", (key,)):
                v = dict(row)
                trace = con.execute("SELECT trace FROM inference WHERE version=?", (v["id"],)).fetchone()
                v["trace"] = json.loads(trace[0]) if trace and trace[0] else None
                for name in ("request", "result"):
                    v[name] = json.loads(v[name])
                for table in ("copies", "edits"):
                    v[table] = [
                        dict(x)
                        for x in con.execute(
                            f"SELECT * FROM {table} WHERE version=? ORDER BY rowid", (v["id"],)
                        )
                    ]
                versions.append(v)
            return {**dict(session), "versions": versions}

    def delete(self, key):
        with self.db() as con:
            self.invalidate(con, key)
            con.execute("DELETE FROM sessions WHERE id=?", (key,))

    def authorize(self, key, allowed):
        with self.db() as con:
            if not allowed:
                self.invalidate(con, key)
            con.execute("UPDATE sessions SET training=? WHERE history=1 AND id=?", (allowed, key))

    def metrics(self):
        with self.db() as con:
            return [
                dict(row)
                for row in con.execute(
                    """
                SELECT s.id, s.scene, s.started, min(v.created) generated,
                  min(CASE WHEN c.confirmed IS NOT NULL THEN c.copied END)-s.started first_usable_ms,
                  count(c.id)-count(c.confirmed) unconfirmed, count(c.confirmed) confirmed,
                  (SELECT coalesce(sum(ended-e.started),0) FROM edits e
                   JOIN versions w ON e.version=w.id WHERE w.session=s.id) edit_ms
                FROM sessions s JOIN versions v ON s.id=v.session
                LEFT JOIN copies c ON c.version=v.id GROUP BY s.id
            """
                )
            ]
