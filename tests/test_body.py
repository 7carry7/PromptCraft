import json

import pytest

from promptcraft.core.engine import generate
from promptcraft.core.models import Request
from promptcraft.data import body
from promptcraft.data.chat import completion, prompt
from promptcraft.generators import runtime


def test_body_projection():
    req = Request(scene="ad_video", brief="银色水杯，2镜，6秒，不露脸")
    base = generate(req)
    target = base.model_copy(deep=True)
    texts = {"s1": "侧光下拍摄完整外形。", "s2": "切换至边缘特写。"}
    for b in target.blocks:
        b.text = body.fixed(b.model_dump(exclude_none=True), base.protected) + texts[b.id]
    row = dict(prompt=prompt(req, base), completion=completion(req, base, target))
    projected = body.project(row)
    assert projected["prompt"] == body.messages(prompt(req, base))
    raw = projected["completion"][0]["content"]
    assert json.loads(raw) == texts
    assert body.restore(req, base, raw).blocks == target.blocks
    assert (
        body.project(
            dict(prompt=row["prompt"], chosen=row["completion"], rejected=row["completion"])
        )["chosen"]
        == projected["completion"]
    )


@pytest.mark.parametrize(
    "raw",
    [
        "{}",
        '{"p1":""}',
        '{"p1":"请仅依据已有材料，"}',
        '{"p1":"章节编号及出处。章节编号及出处。章节编号及出处。"}',
        '{"p1":"a","p1":"b"}',
        '{"p1":"无依据 2024 年"}',
        '{"p1":1}',
        '{"p1":"a","p2":"b"}',
    ],
)
def test_invalid_body(raw):
    req = Request(scene="ppt", brief="实验汇报，1页")
    with pytest.raises(ValueError):
        body.restore(req, generate(req), raw)


def test_edit_scope():
    old = generate(Request(scene="ppt", brief="项目总结，3页"))
    req = Request(scene="ppt", action="revise", previous=old, brief="第2页换成表格")
    base = generate(req)
    result = body.restore(req, base, '{"p2":"用两栏表格标注日期和来源。"}')
    assert result.blocks[0] == old.blocks[0] and result.blocks[2] == old.blocks[2]
    assert result.blocks[1].pages == (2, 2)
    with pytest.raises(ValueError):
        body.restore(req, base, '{"p1":"错误范围"}')


def test_manifest_routing(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "LOCAL", tmp_path)
    monkeypatch.setattr(runtime, "identity", lambda key: {"base": key})
    path = tmp_path / "adapters/qwen4/M1"
    path.mkdir(parents=True)
    (path / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": runtime.MODELS["qwen4"]})
    )
    (path / "adapter_model.safetensors").touch()
    manifest = path / "manifest.json"
    manifest.write_text('{"base":"qwen4","version":"M1","protocol":"body-v1"}')
    req = Request(scene="ppt", brief="项目总结，1页")

    def call(messages, key, version, budget, prefix):
        assert prefix == "" and messages == body.messages(prompt(req, generate(req)))
        return '{"p1":"列表对比已完成与待办工作。"}'

    monkeypatch.setattr(runtime, "call", call)
    out, trace = runtime.infer(req, "M1")
    assert trace["success"] and out.blocks[0].text.startswith("列表")
    manifest.write_text('{"base":"qwen4","version":"M1","protocol":"unknown"}')
    assert not runtime.infer(req, "M1")[1]["success"]


def test_repetition_guard_excludes_prompt():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    guard = body.decoding(8)["logits_processor"][0]
    ids = torch.arange(8).repeat(3).reshape(1, -1)
    for length in (8, 15):
        assert torch.isfinite(guard(ids[:, :length], torch.zeros(1, 10))).all()
    scores = guard(ids[:, :23], torch.zeros(1, 10))
    assert scores[0, 7].isneginf() and scores[0, 8].isfinite()


def test_wrapper_does_not_relax_constraints():
    req = Request(scene="ppt", brief="项目总结，1页")
    base = generate(req)
    raw = '{"output":{"p1":"列出待核实事项。"}}'
    with pytest.raises(ValueError):
        body.restore(req, base, raw)
    assert body.restore(req, base, raw, allow_wrapper=True).blocks[0].text == "列出待核实事项。"
    for bad in [
        '{"output":{"p1":"列出数据"},"extra":1}',
        '{"output":{"p2":"越界"}}',
        '{"output":{"p1":"下降30%"}}',
        '{"output":{"p1":"a","p1":"b"}}',
    ]:
        with pytest.raises(ValueError):
            body.restore(req, base, bad, allow_wrapper=True)


@pytest.mark.parametrize(
    "scene,brief,key",
    [
        ("ppt", "水库巡检复盘，1页", "p1"),
        ("ad_video", "竹编灯笼，单镜头，不露脸", "s1"),
    ],
)
def test_preference_roundtrip(scene, brief, key):
    from promptcraft.data.pipeline import Sample, dialogs

    req = Request(scene=scene, brief=brief)
    base = generate(req)
    texts = (
        ["列出待核查项目。", "标出资料缺口。"]
        if scene == "ppt"
        else ["侧光勾勒轮廓。", "正面展示整体。"]
    )
    a, b = [{key: text} for text in texts]
    pair = Sample(
        id="pair",
        group_id="pair",
        source="synthetic",
        request=req,
        reason="文本偏好",
        target=body.restore(req, base, json.dumps({"output": a}), allow_wrapper=True),
        rejected=body.restore(req, base, json.dumps(b)),
    )
    row = body.project(dialogs(pair))
    assert row["prompt"] == body.messages(prompt(req, base))
    assert json.loads(row["chosen"][0]["content"]) == a
    assert json.loads(row["rejected"][0]["content"]) == b
