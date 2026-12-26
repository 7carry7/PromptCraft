import json

import pytest

from promptcraft.core.engine import generate
from promptcraft.core.models import Request
from promptcraft.storage.store import Store
from promptcraft.storage import store


@pytest.mark.parametrize("history", [False, True])
def test_storage_and_privacy(tmp_path, monkeypatch, history):
    db = tmp_path/"history.sqlite3"
    clock = iter([2000, 3100, 4000, 4500, 5000, 5500])
    monkeypatch.setattr(store, "now", lambda: next(clock))
    text = "测试原文唯一标记"
    req = Request(scene="ppt", brief=text)
    r = generate(req)
    st = Store(db)
    saved = st.save(req, r, None, 1000, history, False, text, [])
    key, v1 = saved["session"], saved["version"]
    c1 = st.copy(v1, None)
    v2 = st.save(req, r, v1, 1000, history, False, text, [(3500, 3750)])["version"]
    c2 = st.copy(v2, None)
    assert st.metrics()[0]["first_usable_ms"] is None
    st.confirm(c2, text, 2, text)
    st.confirm(c2, text+"补记", 3, text)
    assert st.metrics() == [dict(id=key, scene="ppt", started=1000, generated=2000,
                                 first_usable_ms=3500, confirmed=1, unconfirmed=1, edit_ms=250)]
    assert not st.history(training=True)
    st.authorize(key, True)
    if history:
        assert st.history(training=True)[0]["id"] == key
        record = Store(db).record(key)
        first, second = record["versions"]
        assert first["copies"][0]["id"] == c1
        assert first["copies"][0]["confirmed"] is None
        assert second["parent"] == v1
        assert second["copies"][0]["confirmed"] == 5000
        assert second["copies"][0]["reworks"] == 3
        assert text+"补记" in json.dumps(record, ensure_ascii=False)
        st.authorize(key, False)
        assert not st.history(training=True)
        st.authorize(key, True)
        st.delete(key)
        assert Store(db).metrics() == []
    reopened = Store(db)
    assert not reopened.history() and not reopened.history(training=True)
    with pytest.raises(ValueError):
        reopened.record(key)
    assert all(text.encode() not in f.read_bytes() for f in tmp_path.rglob("*") if f.is_file())


def test_transaction(tmp_path):
    st = Store(tmp_path/"history.db")
    request = Request(scene="ad_video", brief="铅笔")
    with pytest.raises(ValueError):
        st.save(request, generate(request), None, 0, True, True, "", [(20, 10)])
    assert not st.history()
