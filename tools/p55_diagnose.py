"""Paired first-block ablation on validation, with frozen expanded M1."""

import json
from statistics import mean
from promptcraft.paths import LOCAL, offline
from promptcraft.data.pipeline import Sample, read, digest, dialogs
from promptcraft.data.chat import compact, encode, merge, selected
from promptcraft.generators.runtime import tokenizer, load_base
from promptcraft.training.dataset import snapshot
from promptcraft.training.bench import dump


def main():
    offline()
    import torch
    from peft import PeftModel
    from promptcraft.training.validation import inputs

    path = LOCAL / "snapshots/expanded"
    snapshot(path, "qwen4")
    rows = [
        Sample.model_validate(x)
        for x in read(LOCAL / "expanded.jsonl")
        if x["split"] == "validation"
    ]
    assert [dialogs(r) for r in rows] == read(path / "validation-sft.jsonl")
    tok = tokenizer("qwen4")
    sets = {"legacy": [], "order": []}
    for r in rows:
        base, old, ids = inputs(tok, r.request)
        block = selected(r.request, base)[0]
        head = old.split(',"blocks":[')[0] + ',"blocks":['
        fields = json.loads(old[len(head) :] + '"}')
        aligned = head + compact({k: fields[k] for k in ("id", "title", "text")})[:-2]
        row = dialogs(r)
        answer = row["completion"][0]["content"]
        target = json.loads(answer)["blocks"][0]["text"]
        prefix = encode(tok, row["prompt"])
        full = encode(tok, row["prompt"], row["completion"])[0]
        for key, pre in zip(sets, [old, aligned]):
            ctx = prefix + tok.encode(pre, add_special_tokens=False)
            body = target.removeprefix(fields["text"])
            sets[key].append(
                (
                    r,
                    base,
                    pre,
                    ctx,
                    dict(
                        id=r.id,
                        scene=r.request.scene,
                        exact=ctx == full[: len(ctx)],
                        chars=answer.startswith(pre),
                        body=body,
                    ),
                )
            )
    run = LOCAL / "runs/large-mix"
    assert (
        digest(run / "adapter/adapter_model.safetensors")
        == json.loads((run / "metrics.json").read_text("utf8"))["weights"]
    )
    base, _ = load_base("qwen4")
    model = PeftModel.from_pretrained(base, run / "adapter", local_files_only=True).eval()
    report = {}
    with torch.inference_mode():
        for key, items in sets.items():
            for r, b, pre, ctx, m in items:
                y = tok.encode(m.pop("body"), add_special_tokens=False)
                loss = model(
                    input_ids=torch.tensor([ctx + y], device=model.device),
                    labels=torch.tensor([[-100] * len(ctx) + y], device=model.device),
                    use_cache=False,
                ).loss
                m["loss"] = loss.item()
            print(
                key,
                sum(t[-1]["exact"] for t in items),
                mean(t[-1]["loss"] for t in items),
                flush=True,
            )
            # The two old probes plus three new requests per scene.
            batch = [
                t
                for scene in ("ppt", "ad_video")
                for t in [a for a in items if a[0].request.scene == scene][:4]
            ]
            w = max(len(t[3]) for t in batch)
            x = torch.tensor(
                [[tok.pad_token_id] * (w - len(t[3])) + t[3] for t in batch], device=model.device
            )
            ys = model.generate(
                input_ids=x,
                attention_mask=x.ne(tok.pad_token_id),
                do_sample=False,
                max_new_tokens=384,
                pad_token_id=tok.pad_token_id,
                use_cache=True,
            )
            for (r, b, pre, _, m), y in zip(batch, ys[:, w:]):
                raw = tok.decode(y, skip_special_tokens=True)
                m["pass"] = False
                try:
                    merge(r.request, b, json.loads(pre + raw))
                    m["pass"] = True
                    m["empty"] = raw.startswith('"')
                except (ValueError, TypeError, KeyError) as exc:
                    m["error"] = str(exc)[:80]
            report[key] = [t[-1] for t in items]
            dump(LOCAL / "p55-diagnose.json", report)
            print(key, sum(t[-1]["pass"] for t in batch), flush=True)


if __name__ == "__main__":
    main()
