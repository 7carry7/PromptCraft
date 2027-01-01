"""Aggregate validation and fixed blind labels without reranking on test."""

import json
import sys
from statistics import mean
from p65_data import root, read, digest, grid, verify
from p65_compare import versions
from p65_train import select, metrics
from p6_report import repetition

blind = root / "blind.jsonl"


def show():
    print(digest(blind))
    for i, r in enumerate(read(blind)):
        print(i, r["brief"])
        for j, c in enumerate(r["choices"]):
            try:
                obj = json.loads(c)
                txt = "/".join(obj.get("output", obj).values())
            except (ValueError, AttributeError, TypeError):
                txt = c
            print(j, txt.replace("\n", " "))


def training(m):
    pts = m["train"]["lengths"]
    vals = []
    for e in m["history"]:
        if "eval_loss" in e:
            margin = e["eval_rewards/margins"]
            vals.append(
                dict(
                    step=e["step"],
                    accuracy=e["eval_rewards/accuracies"],
                    loss=e["eval_loss"],
                    margin=margin,
                    unscaled=margin / m.get("dpo", {"beta": 0.1})["beta"],
                )
            )
    return dict(
        settings=m.get("dpo", dict(lr=5e-6, epochs=1, beta=0.1)),
        weights=m["weights"],
        peak_mib=m["peak_mib"],
        steps=m["steps"],
        change=m["change_l2"],
        initial=m["initial"],
        reference_after=m["reference_after"],
        reload=m["reload"],
        train_hash=m["data"]["hashes"]["train-dpo.jsonl"],
        validation_hash=m["data"]["hashes"]["validation-dpo.jsonl"],
        train_pairs=len(pts),
        validation_pairs=len(m["validation"]["lengths"]),
        mean_delta=mean(x["delta"] for x in pts),
        mean_abs_delta=mean(abs(x["delta"]) for x in pts),
        max_abs_delta=max(abs(x["delta"]) for x in pts),
        within5=sum(abs(x["delta"]) <= 5 for x in pts),
        equal=sum(x["delta"] == 0 for x in pts),
        evaluations=vals,
    )


def grade(code):
    if "f" in code or "c" in code or "x" in code:
        return 0
    if "m" in code:
        return 1
    return 2


def labels():
    sig, *codes = (root / "ratings.txt").read_text("utf-8-sig").split()
    assert digest(blind) == sig
    rows = read(blind)
    assert len(codes) == len(rows) == 40
    result = {}
    for r, group in zip(rows, codes):
        flags = group.split("/")
        assert len(flags) == len(r["choices"]) and all(
            f == "-" or (f and set(f) <= set("fcm")) for f in flags
        ), (r["id"], group)
        result[r["id"]] = dict(zip(r["choices"], flags))
    return result


def summary(rows):
    return dict(
        n=len(rows),
        strict=sum(not r["strict"] for r in rows),
        compatible=sum(not r["error"] for r in rows),
        eos=sum(r["eos"] for r in rows),
        tokens=mean(r["tokens"] for r in rows),
        repeat4=mean(repetition(r["raw"]) for r in rows),
        unsupported=sum("f" in r["code"] for r in rows),
        conflict=sum("c" in r["code"] for r in rows),
        missing=sum("m" in r["code"] for r in rows),
        full=sum(grade(r["code"]) == 2 for r in rows),
        content_only=sum(r["code"] in ("-", "-x") for r in rows),
        severe=sum(grade(r["code"]) == 0 for r in rows),
    )


def challenge():
    ref = read(root / "score-M1.jsonl")
    result = {}
    for k in ["M1", "old", *grid]:
        rows = read(root / ("score-" + k + ".jsonl"))
        assert [r["id"] for r in rows] == [r["id"] for r in ref] and len(rows) == 40
        result[k] = {}
        result[k]["errors"] = [r["id"] for r in rows if r["margin"] <= 0]
        for scene in ("all", "ppt", "ad_video"):
            pairs = [
                (a["margin"], b["margin"])
                for a, b in zip(rows, ref)
                if scene in ("all", a["scene"])
            ]
            result[k][scene] = dict(
                n=len(pairs),
                correct=sum(a > 0 for a, b in pairs),
                improved=sum(a > b for a, b in pairs),
                mean_change=mean(a - b for a, b in pairs),
            )
    return result


def report():
    verify()
    chosen = select()
    names = versions(chosen)
    judged = labels()
    train = {k: training(metrics(k)) for k in ["old", *grid]}
    table = {}
    outputs = {}
    for k in names:
        rows = read(root / (k + ".jsonl"))
        assert len(rows) == 40 and set(judged) == {r["id"] for r in rows}
        for r in rows:
            r["code"] = judged[r["id"]][r["raw"]] + ("x" if r["error"] else "")
        outputs[k] = {r["id"]: r for r in rows}
        table[k] = {
            s: summary([r for r in rows if s in ("all", r["scene"])])
            for s in ("all", "ppt", "ad_video")
        }
    scores = []
    for key in judged:
        r = outputs["M1"][key]
        scores.append(
            dict(id=key, task=r["task"], codes={k: outputs[k][key]["code"] for k in names})
        )
    paired = {}
    for k in names:
        if k == chosen:
            continue
        changes = [grade(r["codes"][chosen]) - grade(r["codes"][k]) for r in scores]
        paired[k] = dict(
            up=sum(x > 0 for x in changes),
            down=sum(x < 0 for x in changes),
            tied=changes.count(0),
            identical=sum(outputs[k][i]["raw"] == outputs[chosen][i]["raw"] for i in judged),
        )
    result = dict(
        selection=chosen,
        plan=read(root / "plan.json")[0],
        blind=digest(blind),
        unique=sum(len(v) for v in judged.values()),
        training=train,
        challenge=challenge(),
        challenge_hash=digest(root / "challenge.jsonl"),
        test=table,
        selected_vs=paired,
        ratings=scores,
    )
    (root / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print({k: v["all"] for k, v in table.items()}, paired)


if __name__ == "__main__":
    {"show": show, "report": report}[sys.argv[1]]()
