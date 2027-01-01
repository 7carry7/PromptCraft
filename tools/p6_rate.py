"""Inspect shuffled alternatives, then bind assistant ratings to this sheet only."""

import json
import sys
from collections import Counter
from p6_fresh import root, check, offline, read, write, Sample, digest, sft, LOCAL, Namespace
from promptcraft.data import body
from promptcraft.data.pipeline import dialogs, export
from promptcraft.training.preferences import preferences

run = LOCAL / "runs/p6-fresh"
sheet = root / "pairs/review.jsonl"
reasons = {
    "f": "事实依据或需求符合度更好",
    "a": "可执行细节更清晰",
    "r": "较少重复或空话",
    "t": "无明确优势",
    "x": "两者均不可用",
}


def show():
    pairs = {r["id"]: Sample.model_validate(r) for r in read(root / "pairs/private/pairs.jsonl")}
    print(digest(sheet))
    for i, row in enumerate(read(sheet)):
        r = pairs[row["id"]]
        d = body.project(dialogs(r))
        print(
            i,
            r.request.brief,
            *["/".join(json.loads(d[k][0]["content"]).values()) for k in ("chosen", "rejected")],
            sep="|",
        )


def rate(path):
    sig, *codes = path.read_text("utf-8-sig").split()
    rows = read(sheet)
    if sig != digest(sheet) or len(codes) != len(rows):
        raise ValueError("评审页或行数不一致")
    for row, c in zip(rows, codes):
        if c not in ("t", "x", "lf", "rf", "la", "ra", "lr", "rr"):
            raise ValueError(c)
        row.update(
            vote={"l": "left", "r": "right", "t": "tie", "x": "neither"}[c[0]],
            reviewed=True,
            reason="助手合成文本评审：" + reasons[c[-1]],
        )
    dest = root / "rated"
    write(dest / "private/pairs.jsonl", read(root / "pairs/private/pairs.jsonl"))
    write(dest / "review.jsonl", rows)
    preferences(dest, root / "votes.jsonl")


def fit():
    from promptcraft.generators.runtime import tokenizer, identity
    from promptcraft.training.runner import train

    items = sorted(
        [Sample.model_validate(r) for r in read(root / "votes.jsonl")], key=lambda r: r.id
    )
    inputs = {r["id"]: r for r in read(root / "input.jsonl")}
    for r in items:
        src = inputs[r.id]
        if (
            src["request"] != r.request.model_dump(mode="json", by_alias=True)
            or src["split"] != r.split
            or src["group_id"] != r.group_id
        ):
            raise ValueError(r.id)
    print(Counter((r.request.scene, r.split) for r in items))
    dest = LOCAL / "snapshots/p6-fresh"
    if not dest.exists():
        info = export(
            items, dest, tokenizer=tokenizer("qwen4"), budget=1024, token_identity=identity("qwen4")
        )
        assert info["count"] == len(items)
    for split in ("train", "validation"):
        assert read(dest / (split + "-dpo.jsonl")) == [
            dialogs(r) for r in items if r.split == split
        ]
    train(
        Namespace(
            stage="dpo",
            snapshot=dest,
            base="qwen4",
            output=run,
            sft=sft,
            overfit=False,
            resume=None,
            probe_per_scene=1,
            body_only=True,
        )
    )


if __name__ == "__main__":
    offline()
    check()
    {"show": show, "rate": lambda: rate(root / "codes.txt"), "fit": fit}[sys.argv[1]]()
