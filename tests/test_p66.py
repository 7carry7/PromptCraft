import pytest
import json
from promptcraft.data import body
from promptcraft.training.dataset import check_counterfactual
from promptcraft.core.models import Request
from promptcraft.core.engine import generate
from promptcraft.data.chat import prompt, completion
from promptcraft.data.pipeline import write


@pytest.mark.parametrize(
    "text", ["照片占页面面积的40%", "图表置于右侧，占比约30%", "图表区域占页面60%"]
)
def test_layout_only(text):
    req = Request(scene="ppt", brief="月报，1页")
    raw = json.dumps({"p1": text})
    assert body.restore(req, generate(req), raw).blocks[0].text == text
    with pytest.raises(ValueError):
        body.restore(req, generate(req), raw, allow_layout=False)


@pytest.mark.parametrize(
    "text",
    [
        "预算占比30%",
        "进度为0%",
        "图表显示增长30%",
        "图表占页面120%",
        "图表占页面30%，满意度30%",
        "表格占页面60%，去年增加10人次",
    ],
)
def test_layout_keeps_claims(text):
    req = Request(scene="ppt", brief="月报，1页")
    with pytest.raises(ValueError):
        body.restore(req, generate(req), json.dumps({"p1": text}))


def pairs():
    for state, other in (("已完成", "未启动"), ("未启动", "已完成")):
        req = Request(scene="ppt", brief=f"工程验收，1页，验收{state}")
        base = generate(req)

        def answer(text):
            result = base.model_copy(deep=True)
            result.blocks[0].text = "标注验收" + text
            return completion(req, base, result)

        yield dict(prompt=prompt(req, base), chosen=answer(state), rejected=answer(other))


@pytest.mark.parametrize("change", ["none", "same", "origin", "labels", "group"])
def test_symmetric_preferences(tmp_path, change):
    meta = []
    for split in ("train", "validation"):
        rows = list(pairs())
        items = [
            dict(
                split=split,
                scene="ppt",
                source="synthetic",
                template="counterfactual-v1",
                group_id=split,
            )
            for i in range(2)
        ]
        if split == "train":
            if change == "same":
                rows[0]["prompt"] = rows[1]["prompt"]
            if change == "origin":
                items[0]["source"] = "history"
            if change == "labels":
                rows[1]["chosen"] = rows[0]["chosen"]
            if change == "group":
                items[0]["group_id"] = "unexpected"
        write(tmp_path / (split + "-dpo.jsonl"), rows)
        meta.extend(items)
    if change == "none":
        check_counterfactual(tmp_path, meta)
    else:
        with pytest.raises(ValueError):
            check_counterfactual(tmp_path, meta)
