"""Run frozen test once per named checkpoint, under the same batched decoding protocol."""

import json
import sys
from statistics import mean
from promptcraft.paths import LOCAL, offline
from promptcraft.data.pipeline import Sample, read, write, digest, dialogs
from promptcraft.data.chat import merge, encode, selected
from promptcraft.core.models import render
from promptcraft.training.dataset import snapshot
from promptcraft.training.bench import dump
from promptcraft.generators.runtime import tokenizer, load_base


def evaluate(names):
    offline()
    import torch
    from peft import PeftModel
    from promptcraft.training.validation import inputs

    path = LOCAL / "snapshots/expanded"
    info = snapshot(path, "qwen4")
    pairs = LOCAL / "snapshots/expanded-dpo"
    pair_info = snapshot(pairs, "qwen4")
    assert pair_info["tokenizer"] == info["tokenizer"]
    held = read(pairs / "validation-dpo.jsonl")
    rows = [
        Sample.model_validate(x) for x in read(LOCAL / "expanded.jsonl") if x["split"] == "test"
    ]
    assert len(rows) == 40 and [dialogs(x) for x in rows] == read(path / "test-sft.jsonl")
    tok = tokenizer("qwen4")
    groups = []
    for r in rows:
        base, prefix, ids = inputs(tok, r.request)
        groups.append((r, base, prefix, ids))
    # Group by the requested layout to reduce padding.
    groups.sort(
        key=lambda g: (len(g[1].blocks) if g[0].request.action != "revise" else 1, len(g[3]))
    )
    base, _ = load_base("qwen4")
    model = None
    for name in names:
        run = LOCAL / "runs" / name
        log = json.loads((run / "metrics.json").read_text("utf8"))
        assert log["status"] == "passed" and log["data"]["tokenizer"] == info["tokenizer"]
        assert digest(run / "adapter/adapter_model.safetensors") == log["weights"]
        if model is None:
            model = PeftModel.from_pretrained(
                base, run / "adapter", adapter_name=name, local_files_only=True
            )
        else:
            model.load_adapter(run / "adapter", name, local_files_only=True)
        model.set_adapter(name)
        model.requires_grad_(False).eval()
        # Mean negative log-likelihood of each complete held-out answer.
        losses = {}
        with torch.inference_mode():
            for r in rows:
                row = dialogs(r)
                ids, labels = encode(tok, row["prompt"], row["completion"])
                loss = model(
                    input_ids=torch.tensor([ids], device=model.device),
                    labels=torch.tensor([labels], device=model.device),
                    use_cache=False,
                ).loss
                losses[r.id] = loss.item()
        print(name, "nll", mean(losses.values()), flush=True)
        dump(run / "test-loss.json", losses)
        # Same validation pairs for both policy/reference comparisons.
        gaps = []
        with torch.inference_mode():
            for item in held:
                scores = []
                for side in ("chosen", "rejected"):
                    ids, labels = encode(tok, item["prompt"], item[side])
                    loss = model(
                        input_ids=torch.tensor([ids], device=model.device),
                        labels=torch.tensor([labels], device=model.device),
                        use_cache=False,
                    ).loss
                    scores.append(-loss.item() * sum(v != -100 for v in labels))
                gaps.append(scores[0] - scores[1])
        dump(run / "held-gaps.json", gaps)
        print(name, "scored", len(gaps), flush=True)
        torch.cuda.empty_cache()
        results = []
        for offset in range(0, 40, 10):
            part = groups[offset : offset + 10]
            width = max(len(g[3]) for g in part)
            limit = min(384, 1024 - width)
            assert limit > 0
            x = torch.tensor(
                [[tok.pad_token_id] * (width - len(g[3])) + g[3] for g in part], device=model.device
            )
            with torch.inference_mode():
                ys = model.generate(
                    input_ids=x,
                    attention_mask=x.ne(tok.pad_token_id),
                    use_cache=True,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                    max_new_tokens=limit,
                )
            for (r, template, prefix, ids), y in zip(part, ys[:, width:].tolist()):
                if tok.eos_token_id in y:
                    y = y[: y.index(tok.eos_token_id) + 1]
                raw = prefix + tok.decode(y, skip_special_tokens=True)
                error = text = ""
                empty = False
                try:
                    result = merge(r.request, template, json.loads(raw))
                    b = selected(r.request, result)[0]
                    start = (
                        "请仅依据已有材料，"
                        if r.request.scene == "ppt"
                        else f"{b.duration_s:g} 秒。" + "。".join(template.protected) + "。"
                    )
                    empty = not b.text.removeprefix(start).strip()
                    text = render(result)
                except (ValueError, TypeError, KeyError) as exc:
                    error = str(exc)
                results.append(
                    dict(
                        id=r.id,
                        scene=r.request.scene,
                        action=r.request.action,
                        error=error,
                        text=text,
                        raw=raw,
                        tokens=len(y),
                        limit=limit,
                        nll=losses[r.id],
                        empty=empty,
                        capped=len(y) == limit and y[-1] != tok.eos_token_id,
                    )
                )
            print(name, len(results), sum(not r["error"] for r in results), flush=True)
        write(run / "expanded-test.jsonl", results)
        report = {"test_sha256": info["hashes"]["test-sft.jsonl"], "weights": log["weights"]}
        for key in ("all", "ppt", "ad_video", "create", "rewrite", "revise"):
            subset = [r for r in results if key in ("all", r["scene"], r["action"])]
            report[key] = dict(
                n=len(subset),
                passed=sum(not r["error"] for r in subset),
                nll=mean(r["nll"] for r in subset),
                no_first_body=sum(r["empty"] for r in subset),
                nonempty_passed=sum(not r["empty"] and not r["error"] for r in subset),
                capped=sum(r["capped"] for r in subset),
                tokens=mean(r["tokens"] for r in subset),
            )
        dump(run / "expanded-test.json", report)
        print(report, flush=True)


if __name__ == "__main__":
    evaluate(sys.argv[1:])
