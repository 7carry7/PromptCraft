"""Blind review of new unique generations with frozen historical scores."""

import random, sys, json
from p67_eval import (
    select,
    verify,
    read,
    write,
    digest,
    root,
    results,
    load_set,
    selected,
    metrics,
    grid,
    valid,
    echo,
    repetition,
    finalists,
)
from p66_compare import outputs, paths
from p66_report import ratings, summary


def sheet(s):
    return root / (s + "-blind.jsonl")


def labels(s):
    return root / (s + "-ratings.txt")


def versions(s):
    rows = load_set(s)
    if s == "transfer":
        return {k: results(s, k, rows) for k in finalists()}
    return {
        **{k: outputs(s, k) for k in paths},
        **{k: results(s, k, rows) for k in (selected(), "mixed67")},
    }


def prepare(s):
    known = {} if s == "transfer" else ratings(s)
    new = versions(s)
    rng = random.SystemRandom()
    rows = load_set(s)
    rng.shuffle(rows)
    blind = []
    for r in rows:
        choices = list(
            dict.fromkeys(
                t[r.id]["raw"] for t in new.values() if (r.id, t[r.id]["raw"]) not in known
            )
        )
        rng.shuffle(choices)
        blind.append(dict(id=r.id, brief=r.request.brief, choices=choices))
    if not sheet(s).exists():
        write(sheet(s), blind)
    print(s, digest(sheet(s)), sum(len(r["choices"]) for r in blind))


def show(s, start=0, end=40):
    for i, row in enumerate(read(sheet(s))):
        if start <= i < end:
            print(i, row["brief"])
            for c in row["choices"]:
                try:
                    obj = json.loads(c)
                    print("/".join(obj.get("output", obj).values()))
                except (ValueError, TypeError, AttributeError):
                    print(c)


def evaluate(s, old):
    codes = {} if s == "transfer" else ratings(s)
    sig, *groups = labels(s).read_text("utf-8-sig").split()
    assert sig == digest(sheet(s)) and len(groups) == len(load_set(s))
    samples = {r.id: r for r in load_set(s)}
    for i, (row, g) in enumerate(zip(read(sheet(s)), groups, strict=True)):
        assert row["brief"] == samples[row["id"]].request.brief
        choices = row["choices"]
        if not choices:
            assert g == "_", i
            continue
        assert len(choices) == len(g) and set(g) <= set("+mcf"), (i, g, len(choices))
        for raw, c in zip(choices, g):
            assert (row["id"], raw) not in codes
            codes[row["id"], raw] = "-" if c == "+" else c
    table = {}
    data = versions(s)
    for k, items in data.items():
        for key, r in items.items():
            row = samples[key]
            r["group"] = row.group_id
            r["code"] = codes[key, r["raw"]]
            r["pass"] = r["code"] == "-" and not r["error"]
            r["layout_pass"] = r["code"] == "-" and valid(row, r)
            r["clean"] = (
                r["layout_pass"] and r["eos"] and not echo(r) and repetition(r["raw"]) < 0.2
            )
        table[k] = {}
        for scene in ("ppt", "ad_video", "all"):
            part = [r for r in items.values() if scene in (r["scene"], "all")]
            a = summary(part)
            if k in paths and s != "transfer":
                assert a == old[s]["table"][k][scene], (s, k, scene)
            a["clean"] = sum(r["clean"] for r in part)
            if s == "pairs":
                groups = {r["group"] for r in part}
                a["clean_both"] = sum(
                    all(r["clean"] for r in part if r["group"] == g) for g in groups
                )
            table[k][scene] = a
        print(
            s,
            k,
            *[
                table[k]["all"].get(i, "")
                for i in (
                    "echo",
                    "looping",
                    "repeat4",
                    "layout_passed",
                    "layout_both",
                    "clean",
                    "clean_both",
                    "eos",
                )
            ],
        )
    changes = {}
    for k in (selected(), "mixed67"):
        changes[k] = {}
        for ref in ("M1", "P6", "sft", "mixed", selected()):
            delta = [int(data[k][i]["clean"]) - int(data[ref][i]["clean"]) for i in samples]
            changes[k][ref] = [delta.count(1), delta.count(-1), delta.count(0)]
    return dict(
        table=table,
        changes=changes,
        blind=sig,
        hash=digest(labels(s)),
        ratings=[
            dict(
                id=i,
                codes={k: t[i]["code"] for k, t in data.items()},
                clean={k: t[i]["clean"] for k, t in data.items()},
            )
            for i in samples
        ],
    )


def report():
    plan = verify()
    select()
    (config,) = read(root / "selection.json")
    old = json.loads((root.parent.parent / "docs/P66-metrics.json").read_text("utf8"))
    for k in paths:
        assert metrics(k)["weights"] == old["config"]["weights"][k]
    training = {}
    for k in ("sft", *grid, "mixed67"):
        m = metrics(k)
        training[k] = {
            f: m[f]
            for f in (
                "weights",
                "parent",
                "steps",
                "sft_lr",
                "dpo",
                "change_l2",
                "peak_mib",
                "reload",
                "seed",
            )
            if f in m
        }
        training[k]["eval_loss"] = next(v["eval_loss"] for v in m["history"] if "eval_loss" in v)
        if k == "mixed67":
            training[k]["eval"] = next(v for v in m["history"] if "eval_loss" in v)
    result = dict(
        plan=plan,
        selection=config,
        baselines=old["config"]["weights"],
        training=training,
        transfer_hash=digest(root / "transfer.jsonl"),
        **{s: evaluate(s, old) for s in ("pairs", "replay", "transfer")},
    )
    (root / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        for s in ("pairs", "replay", "transfer"):
            prepare(s)
    elif sys.argv[1] == "report":
        report()
    else:
        show(sys.argv[1], *map(int, sys.argv[2:]))
