"""Export anonymized, paired comparisons without the original requests or responses."""

import json
import math
from statistics import mean
from collections import Counter
from pathlib import Path
from promptcraft.paths import LOCAL
from promptcraft.data.pipeline import read, digest
from promptcraft.training.bench import dump


def load(path):
    return json.loads(path.read_text("utf8"))


def compare(before, after):
    assert before.keys() == after.keys()
    out = {}
    for group in ("all", "ppt", "ad_video"):
        ids = [i for i in before if group == "all" or before[i]["scene"] == group]
        diff = [after[i]["nll"] - before[i]["nll"] for i in ids]

        def usable(r):
            return not r["error"] and not r["empty"]

        out[group] = dict(
            mean_nll_change=mean(diff),
            lower_nll=sum(x < 0 for x in diff),
            gained=sum(not usable(before[i]) and usable(after[i]) for i in ids),
            lost=sum(usable(before[i]) and not usable(after[i]) for i in ids),
        )
    return out


def export_report():
    runs = LOCAL / "runs"
    results = {}
    details = {}
    snap = LOCAL / "snapshots/expanded"
    pairs = LOCAL / "snapshots/expanded-dpo"
    val = [r for r in read(pairs / "metadata.jsonl") if r["split"] == "validation"]
    report = dict(
        runs=results,
        preferences={},
        changes={},
        pair_hash=digest(pairs / "validation-dpo.jsonl"),
        test_hash=digest(snap / "test-sft.jsonl"),
    )
    for name in ["mix", "preference", "large-mix", "large-preference"]:
        path = runs / name
        log = load(path / "metrics.json")
        test = load(path / "expanded-test.json")
        assert test["test_sha256"] == report["test_hash"] and test["weights"] == log["weights"]
        results[name] = dict(
            test=test,
            steps=log["steps"],
            peak_mib=log["peak_mib"],
            change_l2=log["change_l2"],
            reload=log["reload"],
            validation=[row for row in log["history"] if "eval_loss" in row],
        )
        rows = read(path / "expanded-test.jsonl")
        details[name] = {r["id"]: r for r in rows}
        assert len(details[name]) == 40
        results[name]["failures"] = dict(
            Counter(
                (
                    "cap"
                    if r["capped"]
                    else (
                        "layout"
                        if "编号" in r["error"]
                        else (
                            "unsupported"
                            if "无来源" in r["error"]
                            else "protected" if "移除" in r["error"] else "other"
                        )
                    )
                )
                for r in rows
                if r["error"]
            )
        )
        if name.endswith("preference"):
            ref = runs / name.replace("preference", "mix")
            assert log["parent"] == load(ref / "metrics.json")["weights"]
            assert log["initial"]["reference"] == log["reference_after"]
            results[name].update(initial=log["initial"], reference_after=log["reference_after"])
            deltas = [
                0.1 * (p - r)
                for p, r in zip(
                    load(path / "held-gaps.json"), load(ref / "held-gaps.json"), strict=True
                )
            ]
            assert len(deltas) == len(val)
            report["preferences"][name] = {}
            for group in ("all", "ppt", "ad_video"):
                ds = [d for d, m in zip(deltas, val) if group == "all" or m["scene"] == group]
                report["preferences"][name][group] = dict(
                    n=len(ds),
                    wins=sum(d > 0 for d in ds),
                    accuracy=mean(d > 0 for d in ds),
                    margin=mean(ds),
                    loss=mean(math.log1p(math.exp(-d)) for d in ds),
                )
    for a, b in [
        ("mix", "large-mix"),
        ("preference", "large-preference"),
        ("large-mix", "large-preference"),
    ]:
        report["changes"][a + " to " + b] = compare(details[a], details[b])
    dump(Path("docs/扩充实验指标.json"), report)
    print(report["preferences"], report["changes"])


if __name__ == "__main__":
    export_report()
