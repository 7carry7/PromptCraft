"""Frozen M1 test replay. Preserve old batch membership and per-batch token limits."""

import json
from statistics import mean
from pathlib import Path
from promptcraft.paths import LOCAL, offline
from promptcraft.data import body
from promptcraft.data.pipeline import Sample, read, write, digest, dialogs
from promptcraft.core.models import render
from promptcraft.generators.runtime import tokenizer, load_base, identity
from promptcraft.training.dataset import snapshot
from promptcraft.training.bench import dump


def summarize(rows):
    out = {}
    for key in ("all", "ppt", "ad_video", "create", "rewrite", "revise"):
        part = [r for r in rows if key in ("all", r["scene"], r["action"])]
        out[key] = dict(
            n=len(part),
            passed=sum(not r["error"] for r in part),
            added=sum(not r["error"] and not r["empty"] for r in part),
            capped=sum(r["capped"] for r in part),
            mean_tokens=mean(r["tokens"] for r in part),
        )
    return out


def main():
    offline()
    import torch
    from peft import PeftModel
    from promptcraft.training.validation import inputs
    from promptcraft.training.dataset import prepare

    path = LOCAL / "snapshots/expanded"
    info = snapshot(path, "qwen4")
    old = LOCAL / "runs/large-mix"
    trials = {}
    for name in ("p55-mix", "p55-slow"):
        p = LOCAL / "runs" / name
        metrics = json.loads((p / "metrics.json").read_text("utf8"))
        assert metrics["data"] == info and metrics["status"] == "passed"
        trials[name] = dict(
            lr=json.loads((p / "config.json").read_text("utf8"))["learning_rate"],
            loss=[r["eval_loss"] for r in metrics["history"] if "eval_loss" in r],
            probes=metrics["M1"],
            weights=metrics["weights"],
        )
    # Select only on validation. Break ties using loss within this protocol.
    winner = min(trials, key=lambda n: (len(trials[n]["probes"]["errors"]), min(trials[n]["loss"])))
    print("Selected", winner, trials, flush=True)
    run = LOCAL / "runs" / winner
    report = json.loads((old / "expanded-test.json").read_text("utf8"))
    log = json.loads((run / "metrics.json").read_text("utf8"))
    assert log["data"] == info and log["status"] == "passed"
    assert report["test_sha256"] == info["hashes"]["test-sft.jsonl"]
    assert report["weights"] == digest(old / "adapter/adapter_model.safetensors")
    assert log["weights"] == digest(run / "adapter/adapter_model.safetensors")
    assert json.loads((run / "adapter/manifest.json").read_text("utf8")) == {
        **identity("qwen4"),
        "version": "M1",
        "protocol": body.PROTOCOL,
    }
    tok = tokenizer("qwen4")
    allrows = [Sample.model_validate(x) for x in read(LOCAL / "expanded.jsonl")]
    features = {}
    for split in ["train", "validation", "test"]:
        data, meta, _ = prepare(path, info, tok, "sft", split, True)
        subset = [r for r in allrows if r.split == split]
        assert [dialogs(r) for r in subset] == read(path / (split + "-sft.jsonl"))
        for r, m, x in zip(subset, meta, data, strict=True):
            base, pre, ids = inputs(tok, r.request, body.PROTOCOL)
            assert (
                m["id"] == r.id
                and not pre
                and x["input_ids"][: x["completion_mask"].index(1)] == ids
            )
            assert x["completion_mask"] == [0] * len(ids) + [1] * (len(x["input_ids"]) - len(ids))
            if split == "test":
                features[r.id] = (r, base, ids)
    before = read(old / "expanded-test.jsonl")
    assert len(before) == len(features) == 40 and {r["id"] for r in before} == features.keys()
    base, _ = load_base("qwen4")
    model = PeftModel.from_pretrained(base, run / "adapter", local_files_only=True).eval()
    # The original training probes used plain greedy decoding. Compare the
    # generated-only repetition guard on identical validation inputs.
    guarded = []
    for probe in read(run / "M1.jsonl"):
        r = next(t for t in allrows if t.id == probe["id"] and t.split == "validation")
        b, _, ids = inputs(tok, r.request, body.PROTOCOL)
        assert ids == probe["ids"]
        x = torch.tensor([ids], device=model.device)
        with torch.inference_mode():
            y = model.generate(
                input_ids=x,
                attention_mask=torch.ones_like(x),
                max_new_tokens=info["budget"] - len(ids),
                do_sample=False,
                use_cache=True,
                pad_token_id=tok.eos_token_id,
                **body.decoding(len(ids)),
            )[0, len(ids) :].tolist()
        raw = tok.decode(y, skip_special_tokens=True)
        error = ""
        try:
            body.restore(r.request, b, raw)
        except ValueError as exc:
            error = str(exc)
        guarded.append(
            dict(
                id=r.id,
                plain=probe["tokens"],
                before_error=bool(probe["error"]),
                guarded=len(y),
                after_error=bool(error),
            )
        )
        print(guarded[-1], flush=True)
    results = []
    for offset in range(0, 40, 10):
        batch = before[offset : offset + 10]
        part = [features[r["id"]] for r in batch]
        width = max(len(t[2]) for t in part)
        limit = batch[0]["limit"]
        assert all(r["limit"] == limit for r in batch) and width + limit <= 1024
        x = torch.tensor(
            [[tok.pad_token_id] * (width - len(ids)) + ids for _, _, ids in part],
            device=model.device,
        )
        with torch.inference_mode():
            ys = model.generate(
                input_ids=x,
                attention_mask=x.ne(tok.pad_token_id),
                max_new_tokens=limit,
                do_sample=False,
                use_cache=True,
                pad_token_id=tok.pad_token_id,
                **body.decoding(width),
            )
        for (r, b, _), y in zip(part, ys[:, width:].tolist()):
            if tok.eos_token_id in y:
                y = y[: y.index(tok.eos_token_id) + 1]
            raw = tok.decode(y, skip_special_tokens=True)
            error = text = ""
            try:
                text = render(body.restore(r.request, b, raw))
            except (ValueError, KeyError, TypeError) as exc:
                error = str(exc)
            results.append(
                dict(
                    id=r.id,
                    scene=r.request.scene,
                    action=r.request.action,
                    raw=raw,
                    text=text,
                    error=error,
                    tokens=len(y),
                    empty=error.startswith("缺少有效正文"),
                    capped=len(y) == limit and y[-1] != tok.eos_token_id,
                    limit=limit,
                )
            )
        print(
            (
                summarize(results)["all"]
                if len(results) == 40
                else (len(results), sum(not r["error"] for r in results))
            ),
            flush=True,
        )
    write(run / "expanded-test.jsonl", results)
    out = dict(
        guarded=guarded,
        trials=trials,
        winner=winner,
        test_sha256=report["test_sha256"],
        old_weights=report["weights"],
        weights=log["weights"],
        before=summarize(before),
        after=summarize(results),
        aligned=len(allrows),
        gained=[
            b["id"]
            for a, b in zip(before, results)
            if (a["error"] or a["empty"]) and not b["error"]
        ],
        lost=[
            b["id"]
            for a, b in zip(before, results)
            if not a["error"] and not a["empty"] and b["error"]
        ],
        validation=[r for r in log["history"] if "eval_loss" in r],
        steps=log["steps"],
        peak_mib=log["peak_mib"],
        change_l2=log["change_l2"],
        reload=log["reload"],
    )
    diag = json.loads((LOCAL / "p55-diagnose.json").read_text("utf8"))
    for key, items in diag.items():
        out[key] = dict(
            exact=sum(m["exact"] for m in items),
            chars=sum(m["chars"] for m in items),
            loss=mean(m["loss"] for m in items),
            probes=sum("pass" in m for m in items),
            passed=sum(m.get("pass", False) for m in items),
            added=sum(m.get("pass", False) and not m["empty"] for m in items),
        )
    dump(run / "expanded-test.json", out)
    dump(Path("docs/P55-metrics.json"), out)


if __name__ == "__main__":
    main()
