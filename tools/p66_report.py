"""Blind assessment. A group passes only when both opposite briefs are handled."""

import json
import re
import sys
from statistics import mean
from p66_data import root, prior, verify, read, digest, paths, body
from p66_compare import outputs, load_set, legacy
from p66_train import metrics
from p6_report import repetition


def sheet(name):
    return root / (name + "-blind.jsonl")


def previous():
    old = json.loads((prior / "metrics.json").read_text("utf8"))
    assert old["blind"] == digest(prior / "blind.jsonl")
    result = {}
    for k, v in legacy.items():
        raw = outputs("replay", k)
        for item in old["ratings"]:
            key = item["id"]
            txt = raw[key]["raw"]
            code = item["codes"][v].replace("x", "")
            assert result.setdefault((key, txt), code) == code
    return result


def questions(name):
    rated = previous() if name == "replay" else {}
    return [
        (r["id"], r["brief"], [c for c in r["choices"] if (r["id"], c) not in rated])
        for r in read(sheet(name))
    ]


def show(name, start=0, end=40):
    print(digest(sheet(name)))
    for i, (_, brief, choices) in enumerate(questions(name)):
        if start <= i < end:
            print(i, brief)
            for j, c in enumerate(choices):
                try:
                    obj = json.loads(c)
                    t = "/".join(obj.get("output", obj).values())
                except (ValueError, TypeError, AttributeError):
                    t = c
                print(j, t.replace("\n", " "))


def ratings(name):
    result = previous() if name == "replay" else {}
    sig, *codes = (root / (name + "-ratings.txt")).read_text("utf-8-sig").split()
    rows = questions(name)
    assert len(rows) == len(codes) == 40 and sig == digest(sheet(name))
    for i, ((key, brief, choices), group) in enumerate(zip(rows, codes)):
        if not choices:
            assert group == "_"
            continue
        assert len(group) == len(choices) and set(group) <= set("+cmf"), (i, group, len(choices))
        for c, g in zip(choices, group):
            result[key, c] = "-" if g == "+" else g
    return result


def echo(r):
    """Every generated block merely copies a substring of the brief."""

    def norm(text):
        return re.sub(r"[\W_]+", "", text)

    try:
        obj = json.loads(r["raw"])
        values = obj.get("output", obj).values()
        return bool(values) and all(norm(t) in norm(r["brief"]) for t in values)
    except (AttributeError, ValueError, TypeError):
        return False


def summary(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r)
    return dict(
        n=len(rows),
        strict=sum(not r["strict"] for r in rows),
        compatible=sum(not r["error"] for r in rows),
        content=sum(r["code"] == "-" for r in rows),
        passed=sum(r["pass"] for r in rows),
        both=sum(all(r["pass"] for r in g) for g in groups.values() if len(g) == 2),
        layout_passed=sum(r["layout_pass"] for r in rows),
        layout_both=sum(all(r["layout_pass"] for r in g) for g in groups.values() if len(g) == 2),
        tokens=mean(r["tokens"] for r in rows),
        repeat4=mean(repetition(r["raw"]) for r in rows),
        echo=sum(echo(r) for r in rows),
        looping=sum(repetition(r["raw"]) >= 0.2 for r in rows),
        filtered=sum(r["layout_pass"] and not echo(r) and repetition(r["raw"]) < 0.2 for r in rows),
        sensitivity={
            str(t): sum(r["layout_pass"] and not echo(r) and repetition(r["raw"]) < t for r in rows)
            for t in (0.1, 0.3)
        },
        eos=sum(r["eos"] for r in rows),
    )


def evaluate(name):
    codes = ratings(name)
    by_id = {r.id: r for r in load_set(name)}
    table = {}
    results = {}
    for k in paths:
        data = outputs(name, k)
        for key, r in data.items():
            row = by_id[key]
            r["code"] = codes[key, r["raw"]]
            r["pass"] = r["code"] == "-" and not r["error"]
            try:
                body.restore(row.request, row.target, r["raw"], allow_wrapper=True)
                r["layout_pass"] = r["code"] == "-"
            except ValueError:
                r["layout_pass"] = False
            r["group"] = row.group_id
            r["axis"] = row.tags[-1]
        table[k] = {
            s: summary([r for r in data.values() if s in (r["scene"], "all")])
            for s in ("all", "ppt", "ad_video")
        }
        if name == "pairs":
            table[k]["axes"] = {
                scene
                + "-"
                + axis: summary(
                    [r for r in data.values() if (r["scene"], r["axis"]) == (scene, axis)]
                )["both"]
                for scene, axis in sorted({(r["scene"], r["axis"]) for r in data.values()})
            }
        results[k] = data
    details = [
        dict(
            id=i,
            codes={k: r[i]["code"] + ("x" if r[i]["error"] else "") for k, r in results.items()},
        )
        for i in by_id
    ]
    changes = {}
    for k, r in results.items():
        changes[k] = {}
        for ref in ("P65", "P6", "sft"):
            delta = [int(r[i]["pass"]) - int(results[ref][i]["pass"]) for i in by_id]
            changes[k][ref] = [delta.count(1), delta.count(-1), delta.count(0)]
    return dict(
        table=table,
        ratings=details,
        changes=changes,
        blind=digest(sheet(name)),
        hash=digest(root / (name + "-ratings.txt")),
    )


def report():
    plan = verify()
    (config,) = read(root / "models.json")
    for k in paths:
        assert metrics(k)["weights"] == config["weights"][k]
    for k, h in config["replay"].items():
        assert digest(prior / (legacy[k] + ".jsonl")) == h
    train = {}
    for k in ("sft", "dpo", "mixed"):
        m = metrics(k)
        train[k] = {
            a: m[a]
            for a in (
                "parent",
                "weights",
                "steps",
                "peak_mib",
                "reload",
                "initial",
                "reference_after",
                "sft_lr",
                "dpo",
                "change_l2",
            )
            if a in m
        }
        train[k]["eval"] = [e for e in m["history"] if "eval_loss" in e]
    result = dict(plan=plan, config=config, training=train)
    for n in ("pairs", "replay"):
        result[n] = evaluate(n)
        for k, v in result[n]["table"].items():
            print(n, k, v["all"], v["ppt"]["passed"], v["ad_video"]["passed"])
    (root / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report()
    else:
        show(sys.argv[1], *map(int, sys.argv[2:]))
