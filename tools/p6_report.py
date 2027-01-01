"""Score frozen, shuffled held-out outputs after recording assistant judgments."""

from collections import Counter
import json
import re
import sys
from statistics import mean
from p6_fresh import check, root, read, write, digest
from p6_rate import run, sheet

blind = run / "fresh-blind.jsonl"


def show():
    print(digest(blind))
    for i, row in enumerate(read(blind)):
        a, b = row["left"], row["right"]
        print(i, row["brief"], a, b if a != b else "=", sep="|")


def repetition(raw):
    try:
        data = json.loads(raw)
        text = "".join(data.get("output", data).values())
    except (ValueError, AttributeError, TypeError):
        text = raw
    text = re.sub(r"\W", "", text)
    spans = [text[i : i + 4] for i in range(len(text) - 3)]
    return 1 - len(set(spans)) / max(1, len(spans)) if spans else 0


def score(rows):
    return dict(
        n=len(rows),
        strict=sum(not r["strict"] for r in rows),
        compatible=sum(not r["error"] for r in rows),
        eos=sum(r["eos"] for r in rows),
        tokens=mean(r["tokens"] for r in rows),
        repeat4=mean(repetition(r["raw"]) for r in rows),
        unsupported=sum("f" in r["flags"] for r in rows),
        conflict=sum("c" in r["flags"] for r in rows),
        actionable=sum("a" in r["flags"] for r in rows),
        redundant=sum("r" in r["flags"] for r in rows),
    )


def report():
    check()
    log = json.loads((run / "metrics.json").read_text("utf8"))
    sig, *codes = (root / "test-codes.txt").read_text("utf-8-sig").split()
    assert sig == digest(blind)
    models = {k: {r["id"]: r for r in read(run / (k + "-fresh.jsonl"))} for k in ("M1", "M2")}
    wanted = {r["id"]: r["request"]["brief"] for r in read(root / "test.jsonl")}
    rows = read(blind)
    assert len(rows) == len(wanted) == len(codes) and {r["id"]: r["brief"] for r in rows} == wanted
    for m in models.values():
        assert {k: r["brief"] for k, r in m.items()} == wanted
    prefs = []
    for row, code in zip(rows, codes):
        l, r, v = code.split("/")
        assert v in ("l", "r", "t", "x") and all(
            re.fullmatch(r"[fcar]+|-", flags) for flags in (l, r)
        )
        key = row["id"]
        a, b = [m[key] for m in models.values()]
        same = a["raw"] == b["raw"]
        assert not same or (l == r and v in ("t", "x"))
        if row["left"] == a["raw"]:
            left, right = "M1", "M2"
        else:
            left, right = "M2", "M1"
        for side, name, flags in (("left", left, l), ("right", right, r)):
            obj = models[name][key]
            assert obj["raw"] == row[side]
            obj["flags"] = flags
        prefs.append(
            dict(
                id=key,
                scene=a["scene"],
                same=same,
                vote={"l": left, "r": right, "t": "tie", "x": "neither"}[v],
                M1=a["flags"],
                M2=b["flags"],
            )
        )
    out = {
        k: log[k]
        for k in (
            "parent",
            "weights",
            "protocol",
            "steps",
            "peak_mib",
            "initial",
            "reference_after",
            "change_l2",
            "reload",
        )
    }
    out.update(
        frozen=read(root / "freeze.json")[0],
        review=digest(sheet),
        blind=sig,
        eval=[r for r in log["history"] if "eval_loss" in r],
        votes=Counter(r["vote"] for r in read(root / "rated/review.jsonl")),
        excluded=Counter(r["error"] for r in read(root / "pairs/excluded.jsonl")),
    )
    for split in ("train", "validation"):
        lengths = log[split]["lengths"]
        out[split] = dict(
            n=len(lengths),
            scenes=Counter(
                r["request"]["scene"] for r in read(root / "votes.jsonl") if r["split"] == split
            ),
            **{k: mean(r[k] for r in lengths) for k in ("chosen", "rejected", "delta")},
        )
    for scene in ("ppt", "ad_video", "all"):
        part = [p for p in prefs if scene in ("all", p["scene"])]
        out[scene] = dict(
            same=sum(p["same"] for p in part),
            votes=Counter(p["vote"] for p in part),
            **{k: score([m[p["id"]] for p in part]) for k, m in models.items()},
        )
    out["ratings"] = prefs
    (run / "fresh-metrics.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps(out["all"], ensure_ascii=False))


if __name__ == "__main__":
    {"show": show, "report": report}[sys.argv[1]]()
