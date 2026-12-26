import json
from pathlib import Path

import pytest

from promptcraft.core.engine import generate
from promptcraft.core.models import Request, Result, millis, render, validate
from promptcraft.core import rules

cases = json.loads((Path(__file__).parent/"fixtures/functional.json").read_text(encoding="utf8"))


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(rules, "LOCAL", tmp_path)


def run(index, **kw):
    case = cases[index]
    if "previous" in case:
        kw.update(previous=run(case["previous"]), action="revise")
    return generate(Request(scene=case["scene"], brief=case["brief"], **kw))


@pytest.mark.parametrize("index", range(10))
def test_functional(index):
    case = cases[index]
    assert case["split"] == "functional"
    r = run(index)
    assert r.status == case["status"]
    text = render(r) + " ".join(r.choices)
    assert all(t in text for t in case["keep"])
    assert not any(t in text for t in case["avoid"])
    assert Result.model_validate_json(r.model_dump_json(by_alias=True)) == r
    c = r.settings
    numbers = ([c.get("page", c["pages"])] + ([c["minutes"]] if "minutes" in c else [])
               if case["scene"] == "ppt" else [c["duration_s"], c["shot_count"]])
    assert numbers == case["numbers"]
    if "previous" in case:
        old = run(case["previous"])
        assert [x.id for x,y in zip(old.blocks, r.blocks) if x != y] == ["p4" if index == 1 else "s2"]


def test_conflict_and_remainder():
    assert not run(8, skip=True).blocks
    assert [b.duration_s for b in run(8, choice=1).blocks] == [3.75]*4
    assert run(8, choice=2).settings["duration_s"] == 20
    r = generate(Request(scene="ad_video", brief="香水 10 秒"))
    assert [millis(b.duration_s) for b in r.blocks] == [3334, 3333, 3333]
    assert "6.667–10 秒" in render(r)
    assert not run(9).subtitle
    with pytest.raises(ValueError):
        millis(0.0001)


def test_missing():
    assert run(7, skip=True).status == "draft"
    assert generate(Request(scene="ppt")).status == "clarify"
    assert generate(Request(scene="ppt", action="revise")).questions
    assert generate(Request(scene="ppt", action="rewrite", old_text="原始数据")).status == "draft"


@pytest.mark.parametrize("span", ["第3页", "第3到6页"])
def test_scope(span):
    old = run(3)
    req = Request(scene="ppt", action="revise", previous=old, brief=span+"换成表格")
    assert generate(req).choices
    result = generate(req.model_copy(update={"confirmed_scope": True}))
    def expand(r):
        return [x.text for x in r.blocks for _ in range(x.pages[0], x.pages[1]+1)]
    assert [i for i,(a,b) in enumerate(zip(expand(old), expand(result)), 1) if a != b] == (
        [3] if span == "第3页" else [3,4,5,6])


def test_protection_and_paste():
    old = run(5)
    req = Request(scene="ad_video", action="revise", previous=old, edit_ids=["s2"])
    with pytest.raises(ValueError, match="移除"):
        generate(req.model_copy(update={"replacement": old.blocks[1].text.replace("别出现人脸", "")}))
    with pytest.raises(ValueError, match="秒数"):
        generate(req.model_copy(update={"replacement": old.blocks[1].text.replace("5 秒", "8 秒")}))
    assert generate(req.model_copy(update={"previous": None, "old_text": render(old),
                                           "brief": "减少镜头运动"})).blocks[1] == run(6).blocks[1]
    assert generate(req.model_copy(update={"brief":"改成 3 秒"})).status == "clarify"
    old.blocks[0].duration_s = 8
    with pytest.raises(ValueError):
        validate(old, "ad_video")


def test_layers(tmp_path):
    r = run(0, preferences={"pages": 5, "language": "en"}, project={"pages": 7, "language": "zh"})
    assert r.settings["pages"] == 6 and r.sources["language"] == "项目"
    (tmp_path/"platforms.yaml").write_text(
        "test: {verified_on: 2026-01-01, source: fixture, durations_s: [6]}", encoding="utf8")
    assert run(5, target_profile="test").choices
    assert "裁剪" in "".join(run(5, target_profile="test", choice=1).notes)


def test_style_and_subject():
    r = generate(Request(scene="ad_video", brief="做个15秒的耳机广告，蓝色背景，镜头静止，不要出现文字"))
    for block in r.blocks:
        assert all(word in block.text for word in ["蓝色背景", "耳机", "固定机位", "不要出现文字"])
        assert "推近" not in block.text
    r = generate(Request(scene="ppt", brief="帮我做一份科研进展报告，十二页，八分钟"))
    assert r.settings["pages"] == 12 and r.settings["minutes"] == 8


def test_structured_rewrite():
    old = run(5)
    r = generate(Request(scene="ad_video", action="rewrite", previous=old, brief="更简洁"))
    assert r.status == "draft" and len(render(r)) < len(render(old))
    assert r.protected == old.protected and "单手打开" in r.blocks[1].text
