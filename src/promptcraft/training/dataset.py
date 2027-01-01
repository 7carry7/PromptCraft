from collections import Counter
from ..data.chat import encode
from ..core.models import Request
from ..core.engine import generate
from ..data.chat import prompt
from ..data.pipeline import read, verify
from ..generators.runtime import identity
from ..storage.store import Store
from ..paths import LOCAL


def snapshot(path, key):
    info = verify(path, Store(LOCAL / "promptcraft.sqlite3"))
    if info["tokenizer"] != identity(key) or not info["budget"]:
        raise ValueError("请用对应基座重新分词导出")
    if "metadata.jsonl" not in info["hashes"]:
        raise ValueError("缺少元数据摘要")
    return info


def check_counterfactual(path, meta):
    """Only admit explicitly authored, reversible synthetic preferences."""
    from ..data.body import project

    groups = set()
    for split in ("train", "validation"):
        rows = read(path / f"{split}-dpo.jsonl")
        entries = [m for m in meta if m["split"] == split]
        if len(entries) != len(rows) or not rows or len(rows) % 2:
            raise ValueError("反事实配对缺失")
        for i in range(0, len(rows), 2):
            a, b = entries[i : i + 2]
            x, y = [project(r) for r in rows[i : i + 2]]
            if (
                a["group_id"] != b["group_id"]
                or a["group_id"] in groups
                or a["scene"] != b["scene"]
                or any(
                    m["source"] != "synthetic"
                    or m.get("history_id")
                    or m["template"] != "counterfactual-v1"
                    for m in (a, b)
                )
                or x["prompt"] == y["prompt"]
                or x["chosen"] == x["rejected"]
                or x["chosen"] != y["rejected"]
                or x["rejected"] != y["chosen"]
            ):
                raise ValueError("反事实答案未对调或来源不符")
            groups.add(a["group_id"])


def prepare(path, info, tok, stage, split, body_only=False):
    name = f"{split}-{stage}.jsonl"
    if name not in info["hashes"]:
        raise ValueError("缺少独立数据 " + name)
    meta = [m for m in read(path / "metadata.jsonl") if m["file"] == name]
    rows = read(path / name)
    if not rows or len(rows) != len(meta):
        raise ValueError("样本数量不符")
    features, stats, counts = [], [], Counter()
    for i, (row, m) in enumerate(zip(rows, meta), 1):
        if split == "validation":
            if "request" not in m:
                raise ValueError("验证集缺少请求，请重新导出快照")
            req = Request.model_validate(m["request"])
            if prompt(req, generate(req)) != row["prompt"]:
                raise ValueError("验证请求与训练模板不匹配")
        if (
            m["line"] != i
            or m["split"] != split
            or m["deleted"]
            or not all(m[k] is True for k in ("reviewed", "authorized", "redacted"))
        ):
            raise ValueError("元数据未通过 " + m["id"])
        if body_only:
            from ..data.body import project

            row = project(row)
        x, lengths = {}, {}
        for side in ["completion"] if stage == "sft" else ["chosen", "rejected"]:
            answer = row[side]
            if len(answer) != 1 or answer[0]["role"] != "assistant":
                raise ValueError("必须只有最后一条回答")
            ids, labels = encode(tok, row["prompt"], answer)
            active = [v for v in labels if v != -100]
            content = answer[0]["content"]
            if (
                len(ids) > info["budget"]
                or active.count(tok.eos_token_id) != 1
                or tok.decode(active).rstrip() != content + tok.eos_token
            ):
                raise ValueError(m["id"] + " 超预算或结束标记错误")
            lengths[side] = len(active)
            if stage == "sft":
                x = dict(input_ids=ids, completion_mask=[int(v != -100) for v in labels])
                counts[m["scene"]] += len(active)
            else:
                x["prompt_input_ids"] = ids[: -len(active)]
                x[side + "_input_ids"] = active
        if stage == "dpo":
            if x["chosen_input_ids"] == x["rejected_input_ids"]:
                raise ValueError("偏好对相同")
            lengths["delta"] = lengths["chosen"] - lengths["rejected"]
        stats.append(dict(id=m["id"], **lengths))
        features.append(x)
    return features, meta, dict(lengths=stats, supervised=counts)


def check_labels(trainer, tok, data):
    for x in data:
        batch = trainer.data_collator([x])
        expected = [v if use else -100 for v, use in zip(x["input_ids"], x["completion_mask"])]
        if batch["labels"][0].tolist() != expected:
            raise ValueError("实际批次监督范围错误")
        yield {"decoded": tok.decode([v for v in expected if v != -100])}
