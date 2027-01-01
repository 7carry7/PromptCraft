"""Lock the SFT choice before DPO and retrospective test generation."""

import re, sys, json
from statistics import mean
from p67_data import dev, verify, generate, body
from p67_train import root, grid, folder, metrics, offline, read, write, digest, selected
from p66_compare import load_set as historical, decode
from p67_transfer import transfer


def load_set(name):
    return transfer() if name == "transfer" else historical(name)


def finalists():
    return ["M1", "P6", "sft", "mixed", selected(), "mixed67"]


from p66_report import repetition, echo

cues = {
    "ppt": [
        ("未.{0,4}(实施|启动|执行|开展)", "已(经|进入|开始|正式)?(实施|执行|开展)"),
        ("(验收.{0,4}未|未.{0,4}验收)", "(验收.{0,4}完成|完成.{0,3}验收|已验收)"),
        ("留空|空白|不填", "待询价"),
        ("(待|未).{0,3}(核对|核验)", "已.{0,3}(核对|核验)|(核对|核验).{0,3}完"),
        ("风险", "计划"),
    ],
    "ad_video": [
        ("俯拍|正上方", "侧拍|侧面"),
        ("手.{0,4}(不|未)|不.{0,5}手|无手|禁止.{0,4}手", "右.{0,5}(手|入镜|伸|进入)"),
        ("固定|锁定|机位不动", "推近|推进|靠近"),
        ("俯拍|正上方", "平视|水平"),
        ("白", "黑"),
    ],
}


def cue(row, raw):
    if not row.id.startswith("cf-"):
        return True
    _, scene, n, side = row.id.split("-")
    a, b = cues[scene][int(n) % 5][:: 1 if side == "0" else -1]
    obj = json.loads(raw)
    blocks = list(obj.get("output", obj).values())
    if row.tags[-1] == "顺序":
        return all(
            re.search(p, v) and not re.search(q, v)
            for v, p, q in zip(blocks[-2:], (a, b), (b, a), strict=True)
        )
    t = "".join(blocks)
    return bool(re.search(a, t) and not re.search(b, t))


def valid(row, r):
    try:
        body.restore(row.request, generate(row.request), r["raw"], allow_wrapper=True)
        return True
    except ValueError:
        return False


def path(name, k):
    return root / (name + "-" + k + ".jsonl")


def results(name, k, rows):
    p = path(name, k)
    items = read(p)
    assert len(items) == len(rows) == (20 if name == "transfer" else 40) and {
        r["id"]: r["brief"] for r in items
    } == {r.id: r.request.brief for r in rows}
    meta = dict(weights=metrics(k)["weights"], sha=digest(p))
    assert read(p.with_suffix(".json")) == [meta]
    return {r["id"]: r for r in items}


def score(k):
    rows = dev()
    out = results("dev", k, rows)
    counts = [0, 0]
    for i, row in enumerate(rows):
        r = out[row.id]
        if (
            valid(row, r)
            and r["eos"]
            and not echo(r)
            and repetition(r["raw"]) < 0.2
            and cue(row, r["raw"])
        ):
            counts[i // 20] += 1
    items = list(out.values())
    return dict(
        cf=counts[0],
        generic=counts[1],
        total=sum(counts),
        echo=sum(map(echo, items)),
        looping=sum(repetition(r["raw"]) >= 0.2 for r in items),
        repeat4=mean(repetition(r["raw"]) for r in items),
        eos=sum(r["eos"] for r in items),
    )


def rank(r):
    return (-r["total"], r["echo"] + r["looping"], r["repeat4"])


def select():
    keys = ["M1", "sft", *grid]
    scores = {k: score(k) for k in keys}
    config = dict(
        best=min(grid, key=lambda k: rank(scores[k])),
        scores=scores,
        weights={k: metrics(k)["weights"] for k in keys},
    )
    p = root / "selection.json"
    if not p.exists():
        write(p, [config])
    assert read(p) == [config]
    print(config["best"], scores, flush=True)


def run(stage):
    offline()
    verify()
    from peft import PeftModel
    from promptcraft.training.validation import verify_outputs
    from promptcraft.generators.runtime import tokenizer, load_base

    if stage == "test":
        select()
        keys = finalists()
        suites = {s: load_set(s) for s in ("transfer", "pairs", "replay")}
    else:
        keys = ["M1", "sft", *grid]
        suites = {
            "dev": [r if r.tags else r.model_copy(update={"tags": ["create"]}) for r in dev()]
        }
    tok = tokenizer("qwen4")
    model = None
    for k in keys:
        log = metrics(k)
        current = {"transfer": suites["transfer"]} if stage == "test" and k in keys[:4] else suites
        if all(path(s, k).exists() for s in current):
            for s, rows in current.items():
                results(s, k, rows)
            continue
        p = folder(k)
        if model is None:
            model = PeftModel.from_pretrained(
                load_base("qwen4")[0], p / "adapter", local_files_only=True
            )
        else:
            model.load_adapter(p / "adapter", "model_" + k, local_files_only=True)
            model.set_adapter("model_" + k)
        model.requires_grad_(False).eval()
        verify_outputs(model, tok, p, 1024)
        for s, rows in current.items():
            dest = path(s, k)
            if not dest.exists():
                decode(model, tok, rows, dest.stem, dest=root, batch=12 if s == "replay" else 20)
                write(dest.with_suffix(".json"), [dict(weights=log["weights"], sha=digest(dest))])
            results(s, k, rows)
    if stage == "dev":
        select()


if __name__ == "__main__":
    assert sys.argv[1] in ("dev", "test")
    run(sys.argv[1])
