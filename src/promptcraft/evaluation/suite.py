import json
import random
from collections import Counter
from pathlib import Path

from ..core.models import Request, render
from ..data.pipeline import read, write
from ..generators.runtime import infer


def cases(path):
    if path.suffix == ".json":
        outputs = []
        for i, case in enumerate(json.loads(path.read_text("utf8"))):
            if case["split"] != "functional":
                raise ValueError("仅接受功能样例")
            req = Request(scene=case["scene"], brief=case["brief"])
            if "previous" in case:
                req.previous = outputs[case["previous"]]
                req.action = "revise"
            outputs.append(infer(req)[0])
            yield f"f{i+1}", req, case
    else:
        for row in read(path):
            if row.get("split") != "validation":
                raise ValueError("本阶段仅评估功能样例和验证集")
            yield row["id"], Request.model_validate(row["request"]), {}


def run(path, version, key, budget, only=None):
    for name, req, case in cases(path):
        if only and name != only:
            continue
        mock = (lambda *_: "{bad json") if version == "mock" else None
        result, trace = infer(req, "B2" if mock else version, key, budget, mock)
        text = render(result) or "\n".join(result.questions + result.choices)
        ok = result.status == case.get("status", "ready") and all(
            t in text for t in case.get("keep", [])
        )
        ok = ok and not any(t in text for t in case.get("avoid", []))
        yield dict(
            id=name,
            request=req.model_dump(mode="json", by_alias=True),
            version=version,
            result=result.model_dump(mode="json", by_alias=True),
            trace=trace,
            text=text,
            passed=ok and (version == "B1" or trace["success"]),
        )


def blind(a, b, dest):
    left, right = read(a), read(b)
    right_by_id = {x["id"]: x for x in right}
    if (
        len(left) != len(right)
        or len(right_by_id) != len(right)
        or len(set(x["id"] for x in left)) != len(left)
    ):
        raise ValueError("样本数量或编号不一致")
    sheet, secret = [], {}
    rng = random.SystemRandom()
    rng.shuffle(left)
    for x in left:
        y = right_by_id.get(x["id"])
        if not y or x["request"] != y["request"]:
            raise ValueError("对比输入不一致")
        if rng.randrange(2):
            x, y = y, x
        secret[x["id"]] = [x["version"], y["version"]]
        sheet.append(
            dict(
                id=x["id"],
                request=x["request"],
                left=x["text"],
                right=y["text"],
                left_scores=[],
                right_scores=[],
                vote="",
                reason="",
            )
        )
    dest.mkdir(parents=True, exist_ok=False)
    write(dest / "review.jsonl", sheet)
    write(dest / "private" / "key.jsonl", [secret])


def report(path):
    rows = read(path)
    if not rows:
        raise ValueError("缺少评测数据")
    if "trace" in rows[0]:
        return dict(
            total=len(rows),
            passed=sum(x["passed"] for x in rows),
            first=sum(x["trace"]["success"] and len(x["trace"]["attempts"]) == 1 for x in rows),
            repaired=sum(x["trace"]["success"] and len(x["trace"]["attempts"]) == 2 for x in rows),
            fallback=sum(
                x["version"] != "B1"
                and x["trace"]["actual"] == "B1"
                and x["result"]["status"] == "draft"
                for x in rows
            ),
        )
    key = read(path.parent / "private" / "key.jsonl")[0]
    if len(rows) != len(key) or set(key) != {r["id"] for r in rows}:
        raise ValueError("未覆盖全部样本")
    tally = Counter()
    for r in rows:
        scores = [r["left_scores"], r["right_scores"]]
        if (
            r["vote"] not in ("left", "right", "tie", "neither")
            or not r["reason"].strip()
            or any(len(s) != 4 or any(type(i) != int or i not in range(3) for i in s) for s in scores)
        ):
            raise ValueError("评分未完成 " + r["id"])
        winner = key[r["id"]][int(r["vote"] == "right")] if r["vote"] in ("left", "right") else r["vote"]
        tally[winner] += 1
    return dict(votes=tally, key=key)
