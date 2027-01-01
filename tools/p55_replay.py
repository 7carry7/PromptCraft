"""Replay saved output only. Keep the frozen strict metrics untouched."""

import json
from pathlib import Path
from promptcraft.core.engine import generate
from promptcraft.data.body import restore
from promptcraft.data.pipeline import Sample, read
from promptcraft.paths import LOCAL
from promptcraft.training.bench import dump


def main():
    path = LOCAL / "runs"
    name = json.loads(Path("docs/P55-metrics.json").read_text("utf8"))["winner"]
    rows = {
        r["id"]: Sample.model_validate(r)
        for r in read(LOCAL / "expanded.jsonl")
        if r["split"] == "test"
    }
    recovered = []
    failures = {}
    outputs = read(path / name / "expanded-test.jsonl")
    assert set(rows) == {r["id"] for r in outputs} and len(outputs) == 40
    for r in outputs:
        req = rows[r["id"]].request
        base = generate(req)
        try:
            result = restore(req, base, r["raw"], allow_wrapper=True)
        except ValueError as e:
            failures[r["id"]] = str(e)
            continue
        if req.action == "revise":
            assert all(
                b == old
                for b, old in zip(result.blocks, req.previous.blocks, strict=True)
                if b.id not in req.edit_ids
            )
        if r["error"]:
            recovered.append(r["id"])
    report = dict(count=len(rows), recovered=recovered, failures=failures)
    print(report)
    dump(path / name / "wrapper-replay.json", report)


if __name__ == "__main__":
    main()
