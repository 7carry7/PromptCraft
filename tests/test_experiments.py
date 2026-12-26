import json
import pytest
from promptcraft.core.engine import generate
from promptcraft.core.models import Request
from promptcraft.data.chat import completion, encode, prompt
from promptcraft.data.pipeline import Sample, assign, audit, export, inspect, read, verify, write
from promptcraft.evaluation.suite import blind, report
from promptcraft.generators.runtime import infer, TooLong, adapter_path
from promptcraft.storage.store import Store


def sample(i=1, **changes):
    req = Request(scene="ppt", brief=f"项目进展{i}，4页")
    row = Sample(
        id=str(i),
        group_id=str(i),
        request=req,
        target=generate(req),
        split="train",
        reason="单元测试",
        source="synthetic",
        authorized=True,
        reviewed=True,
        redacted=True,
    )
    return row.model_copy(update=changes)


def test_split_and_leaks(tmp_path):
    rows = [sample(i, split=None) for i in range(95)]
    assign(rows)
    assert [sum(r.split == s for r in rows) for s in ("train", "validation", "test")] == [60, 15, 20]
    a = sample()
    for b in [
        sample(2, group_id="1", split="test"),
        sample(2, request=a.request, split="validation"),
        sample(2, parent="1"),
        sample(2, source="functional"),
    ]:
        with pytest.raises(ValueError):
            export([a, b], tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_snapshot(tmp_path):
    db = Store(tmp_path / "db")
    a = sample()
    key = db.save(a.request, a.target, None, 0, True, True, "", [])["session"]
    a.source = "history"
    a.history_id = key
    dest = tmp_path / "snapshot"
    info = export(
        [a, sample(2, authorized=False), sample(3, reviewed=False), sample(4, deleted=True)], dest, db
    )
    assert info["excluded"] == ["2", "3", "4"]
    assert verify(dest, db)["count"] == 1
    assert set(read(dest / "train-sft.jsonl")[0]) == {"prompt", "completion"}
    db.authorize(key, False)
    db.authorize(key, True)
    with pytest.raises(ValueError, match="停用"):
        verify(dest, db)
    export([a], tmp_path / "new", db)
    db.delete(key)
    assert (tmp_path / "new" / "DISABLED").exists()
    with pytest.raises(ValueError, match="无可导出"):
        export([a], tmp_path / "new2", db)


def test_preference(tmp_path):
    a = sample()
    a.rejected = a.target.model_copy(deep=True)
    a.rejected.blocks[0].text = "空泛表述"
    export([a], tmp_path / "data")
    path = tmp_path / "data" / "train-dpo.jsonl"
    assert set(read(path)[0]) == {"prompt", "chosen", "rejected"}
    path.write_text("broken")
    with pytest.raises(ValueError, match="校验失败"):
        verify(tmp_path / "data")


class Toy:
    def apply_chat_template(self, seq, **kw):
        return [1, 2] if kw["add_generation_prompt"] else [1, 2, 3, 4]

    def decode(self, ids):
        return str(ids)


def test_supervision(tmp_path):
    a = sample()
    export([a], tmp_path / "ok")
    details = inspect(tmp_path / "ok", Toy(), 3)
    assert details[0]["over"] and details[0]["supervised"] == 2
    with pytest.raises(ValueError, match="零监督"):
        encode(Toy(), [], [{"content": ""}])
    a.target.blocks = []
    assert audit([a])["errors"]


def test_model_repair_and_fallback():
    a = sample()
    good = completion(a.request, a.target, a.target)[0]["content"]
    seq = iter(["bad", good])
    r, t = infer(a.request, "B2", backend=lambda *_: next(seq))
    assert t["success"] and len(t["attempts"]) == 2 and r.blocks == a.target.blocks
    r, t = infer(a.request, "B2", backend=lambda *_: "{}")
    assert r.status == "draft" and t["actual"] == "B1" and len(t["attempts"]) == 2

    def oversize(*args):
        raise TooLong("请选段")

    r, t = infer(a.request, "B2", backend=oversize)
    assert r.status == "clarify" and not t["attempts"] and not r.blocks


def test_adapter_mismatch(tmp_path, monkeypatch):
    from promptcraft.generators import runtime

    monkeypatch.setattr(runtime, "LOCAL", tmp_path)
    monkeypatch.setattr(runtime, "identity", lambda k: {"base": k})
    path = tmp_path / "adapters" / "qwen4" / "M1"
    path.mkdir(parents=True)
    (path / "manifest.json").write_text('{"base":"qwen17","version":"M1"}')
    (path / "adapter_model.safetensors").touch()
    with pytest.raises(ValueError):
        adapter_path("qwen4", "M1")


@pytest.mark.parametrize("scene,brief", [("ppt", "组会 1 页"), ("ad_video", "耳机，单镜，不露脸")])
def test_prefix_maintains_structure(scene, brief):
    from promptcraft.generators.runtime import response_prefix
    from promptcraft.data.chat import merge

    req = Request(scene=scene, brief=brief)
    base = generate(req)
    prefix = response_prefix(prompt(req,base), base)
    tail = '说明已有证据' if scene == "ppt" else '稳定展示外观'
    result = merge(req,base,json.loads(prefix+tail+'"}],"notes":[]}'))
    assert result.global_text == base.global_text
    assert result.blocks[0].text.endswith(tail.split('"')[-1])


def test_unsupported_statistics():
    a = sample()
    response = a.target.model_copy(deep=True)
    response.blocks[0].text = "临床样本分析显示趋势显著（p<0.05，n=120）。"
    raw = completion(a.request, a.target, response)[0]["content"]
    result, trace = infer(a.request, "B2", backend=lambda *_: raw)
    assert not trace["success"] and result.status == "draft"
    assert "无来源" in trace["attempts"][0]["error"]


def test_model_edit():
    old = sample().target
    req = Request(scene="ppt", action="revise", previous=old, brief="第 2 页换成表格")
    base = generate(req)
    assert old.blocks[-1].text not in prompt(req, base)[1]["content"]
    raw = completion(req, base, base)[0]["content"]
    new, t = infer(req, "B2", backend=lambda *_: raw)
    assert t["success"] and new.blocks == base.blocks


def test_blind(tmp_path):
    dest = tmp_path / "review"
    for version in ("B1", "B2"):
        write(tmp_path / version, [dict(version=version, id="1", request={}, text="正文")])
    blind(tmp_path / "B1", tmp_path / "B2", dest)
    sheet = dest / "review.jsonl"
    assert "B1" not in sheet.read_text("utf8")
    with pytest.raises(ValueError):
        report(sheet)
    row = read(sheet)[0]
    row.update(vote="tie", reason="相同", left_scores=[2] * 4, right_scores=[2] * 4)
    sheet.write_text(json.dumps(row), encoding="utf8")
    assert report(sheet)["votes"]["tie"] == 1
