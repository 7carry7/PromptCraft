import json
from types import SimpleNamespace
import pytest
from promptcraft.core.engine import generate
from promptcraft.core.models import Request, render
from promptcraft.data.pipeline import Sample, read, write, export
from promptcraft.training.dataset import prepare, check_labels
from promptcraft.training.preferences import preferences


def pair():
    req = Request(scene="ppt", brief="社区活动汇报，1页")
    a = generate(req)
    b = a.model_copy(deep=True)
    b.blocks[0].text = "用进度表标注负责人和计划日期。"
    return Sample(
        id="a",
        group_id="a",
        request=req,
        source="synthetic",
        split="validation",
        target=a,
        rejected=b,
        authorized=True,
        redacted=True,
        reviewed=True,
        reason="工程",
    )


@pytest.mark.parametrize(
    "vote,reviewed,count",
    [
        ("left", True, 1),
        ("right", True, 1),
        ("tie", True, 0),
        ("neither", True, 0),
        ("left", False, 0),
    ],
)
def test_votes(tmp_path, vote, reviewed, count):
    row = pair()
    raw = row.model_dump(mode="json", by_alias=True)
    write(tmp_path / "private/pairs.jsonl", [raw])
    v = dict(
        id="a",
        request=raw["request"],
        left=render(row.target),
        right=render(row.rejected),
        vote=vote,
        reason="进度分工明确",
        kind="product",
        reviewed=reviewed,
    )
    path = tmp_path / "review.jsonl"
    write(path, [v])
    preferences(tmp_path, tmp_path / "out")
    rows = read(tmp_path / "out")
    assert len(rows) == count
    if count:
        result = Sample.model_validate(rows[0])
        assert render(result.target) == v[vote] and "preference-product" in result.tags
    v["request"]["brief"] += "，增加预算"
    path.write_text(json.dumps(v))
    with pytest.raises(ValueError, match="重新生成"):
        preferences(tmp_path, tmp_path / "bad")


class Tokens:
    eos_token_id = 1
    eos_token = "<end>"

    def apply_chat_template(self, seq, **kwargs):
        if kwargs["add_generation_prompt"]:
            return [2, 3]
        return [2, 3, *map(ord, seq[-1]["content"]), 1]

    def decode(self, ids):
        return "".join(map(chr, ids[:-1])) + self.eos_token


def test_masks_and_lengths(tmp_path):
    r = pair()
    path = tmp_path / "data"
    info = export([r], path, tokenizer=Tokens())
    data, meta, stats = prepare(path, info, Tokens(), "dpo", "validation")
    assert meta[0]["request"]["brief"] == r.request.brief
    assert data[0]["prompt_input_ids"] == [2, 3]
    assert stats["lengths"][0]["delta"] != 0
    with pytest.raises(ValueError, match="独立"):
        prepare(path, info, Tokens(), "dpo", "train")
    with pytest.raises(ValueError, match="超预算"):
        prepare(path, dict(info, budget=5), Tokens(), "dpo", "validation")
    r.rejected = None
    path = tmp_path / "sft"
    info = export([r], path, tokenizer=Tokens())
    data, _, _ = prepare(path, info, Tokens(), "sft", "validation")
    assert data[0]["completion_mask"][:3] == [0, 0, 1]
    fake = SimpleNamespace(
        data_collator=lambda xs: {"labels": [SimpleNamespace(tolist=lambda: [1])]}
    )
    with pytest.raises(ValueError, match="监督范围"):
        list(check_labels(fake, Tokens(), data))


def test_no_bare_reference():
    pytest.importorskip("trl")
    from promptcraft.training.preference_trainer import PairTrainer

    with pytest.raises(ValueError, match="裸基座"):
        with PairTrainer.null_ref_context(SimpleNamespace(ref_adapter_name=None)):
            pytest.fail("不应使用裸基座")
