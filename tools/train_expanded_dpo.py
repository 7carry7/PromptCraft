"""Combine two disjoint blind reviews, preserve original split boundaries and train."""

from collections import Counter
from argparse import Namespace
from promptcraft.paths import LOCAL, offline
from promptcraft.data.pipeline import read, Sample, export, dialogs, write
from promptcraft.training.dataset import snapshot
from promptcraft.generators.runtime import identity, tokenizer
from promptcraft.training.runner import train


def main():
    offline()
    root = LOCAL / "runs/large-pairs"
    items = [
        Sample.model_validate(row)
        for folder in [root, root / "supplement"]
        for row in read(folder / "votes.jsonl")
    ]
    original = LOCAL / "snapshots/expanded"
    snapshot(original, "qwen4")
    by_group = {r["group_id"]: r for r in read(original / "metadata.jsonl")}
    sets = {s: read(original / (s + "-sft.jsonl")) for s in ("train", "validation")}
    assert len({r.group_id for r in items}) == len(items)
    for r in items:
        m = by_group[r.group_id]
        assert m["split"] == r.split and r.split in sets
        assert dialogs(r)["prompt"] == sets[r.split][m["line"] - 1]["prompt"]
    counts = Counter((r.split, r.request.scene) for r in items)
    print(counts, flush=True)
    assert len(counts) == 4 and len(items) >= 80
    # Use the same order each time irrespective of the shuffled review sheets.
    items.sort(key=lambda r: r.id)
    dest = LOCAL / "snapshots/expanded-dpo"
    info = export(
        items, dest, tokenizer=tokenizer("qwen4"), budget=1024, token_identity=identity("qwen4")
    )
    assert info["count"] == len(items)
    write(LOCAL / "expanded-votes.jsonl", [r.model_dump(mode="json", by_alias=True) for r in items])
    train(
        Namespace(
            stage="dpo",
            snapshot=dest,
            base="qwen4",
            output=LOCAL / "runs/large-preference",
            sft=LOCAL / "runs/large-mix",
            overfit=False,
            resume=None,
            probe_per_scene=1,
        )
    )


if __name__ == "__main__":
    main()
