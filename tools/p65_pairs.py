"""One local contrast per M1 draft. Audit exact token lengths after body projection."""

import json
import sys
from collections import Counter
from p65_data import (
    root,
    read,
    write,
    digest,
    offline,
    verify,
    snapshot,
    LOCAL,
    parent,
    body,
    Sample,
    dialogs,
    old,
)
from promptcraft.data.pipeline import export, audit
from promptcraft.data.chat import encode, compact


def drafts():
    raw = {r["id"]: r for r in read(root / "drafts.jsonl")}
    for i, r in enumerate(read(root / "train.jsonl")):
        draft = raw[r["id"]]
        assert draft["brief"] == r["request"]["brief"] and draft["eos"]
        if draft["error"]:
            assert r["id"] in ("fresh-ppt-37", "fresh-ppt-46") and "无来源" in draft["error"]
        obj = json.loads(draft["raw"])
        yield i, Sample.model_validate(r), obj.get("output", obj)


def assemble():
    from p65_edits import edit
    from promptcraft.generators.runtime import tokenizer, identity

    tok = tokenizer("qwen4")
    lengths = []
    rows = []
    records = []
    for i, r, data in drafts():
        chosen, rejected, reason = edit(i, r, dict(data))
        assert list(chosen) == list(rejected) == list(data)
        changes = [k for k in chosen if chosen[k] != rejected[k]]
        assert len(changes) == 1
        base = r.target
        r.target = body.restore(r.request, base, compact(chosen))
        r.rejected = body.restore(r.request, base, compact(rejected))
        r.template = "M1-" + parent
        r.reason = "M1 草稿合成对照改写：" + reason
        r.tags.extend(["preference-text", "synthetic-edit"])
        r.reviewed = True
        row = body.project(dialogs(r))
        for side, obj in [("chosen", chosen), ("rejected", rejected)]:
            assert json.loads(row[side][0]["content"]) == obj
        a, b = [
            sum(y != -100 for y in encode(tok, row["prompt"], row[k])[1])
            for k in ("chosen", "rejected")
        ]
        lengths.append(a - b)
        records.append(
            dict(id=r.id, block=changes[0], reason=reason, chosen=a, rejected=b, delta=a - b)
        )
        if abs(a - b) > 5:
            print(i, reason, a - b)
        rows.append(r)
    print(Counter(lengths), sum(lengths) / len(rows), flush=True)
    assert len(rows) == 84 and max(map(abs, lengths)) <= 5 and abs(sum(lengths)) <= len(rows)
    rows.extend(Sample.model_validate(r) for r in read(root / "validation.jsonl"))
    rows.sort(key=lambda r: r.id)
    assert [(r.id, r.group_id, r.split) for r in rows] == sorted(
        (r["id"], r["group_id"], r["split"]) for r in read(old / "votes.jsonl")
    )
    assert not audit(rows + [Sample.model_validate(r) for r in read(root / "test.jsonl")])["errors"]
    if not snapshot.exists():
        info = export(rows, snapshot, tokenizer=tok, budget=1024, token_identity=identity("qwen4"))
        assert info["count"] == 104
    for split in ("train", "validation"):
        assert [dialogs(r) for r in rows if r.split == split] == read(
            snapshot / (split + "-dpo.jsonl")
        )
    assert digest(snapshot / "validation-dpo.jsonl") == digest(
        LOCAL / "snapshots/p6-fresh/validation-dpo.jsonl"
    )
    write(root / "edits.jsonl", records)
    write(root / "pairs.jsonl", [r.model_dump(mode="json", by_alias=True) for r in rows])


if __name__ == "__main__":
    offline()
    verify()
    if "show" in sys.argv:
        for i, r, d in drafts():
            print(i, r.reason, r.tags[0], *d.values(), sep="|")
    else:
        assemble()
