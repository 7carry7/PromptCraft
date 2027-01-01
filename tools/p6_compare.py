"""Paired, fixed-budget decode. Hide adapter identities for qualitative inspection."""

import json
import random
from p6_fresh import root, sft, check, offline, parent, read, write, digest, Sample
from p6_rate import run
from promptcraft.data import body


def inspect(r, base, raw):
    # Keep the historical metric comparable. Replay the new layout rule separately.
    try:
        body.restore(r.request, base, raw, allow_layout=False)
        return "", ""
    except ValueError as e:
        strict = str(e)
    try:
        body.restore(r.request, base, raw, allow_wrapper=True, allow_layout=False)
        return strict, ""
    except ValueError as e:
        return strict, str(e)


def evaluate():
    offline()
    check()
    import torch
    from peft import PeftModel
    from promptcraft.generators.runtime import tokenizer, load_base
    from promptcraft.training.validation import inputs, verify_outputs
    from promptcraft.training.dataset import snapshot
    from promptcraft.training.preference_trainer import source
    from pathlib import Path

    log = json.loads((run / "metrics.json").read_text("utf8"))
    key = "qwen4"
    if (
        log["status"] != "passed"
        or log["parent"] != parent
        or log["protocol"] != body.PROTOCOL
        or log["weights"] != digest(run / "adapter/adapter_model.safetensors")
        or snapshot(Path(log["snapshot"]), key) != log["data"]
    ):
        raise ValueError("实验版本不一致")
    tok = tokenizer(key)
    model = PeftModel.from_pretrained(
        load_base(key)[0], run / "adapter", local_files_only=True
    ).eval()
    budget = log["data"]["budget"]
    verify_outputs(model, tok, run, budget)
    model.load_adapter(source(sft, key, []), "reference", local_files_only=True)
    rows = [Sample.model_validate(r) for r in read(root / "test.jsonl")]
    rows.sort(key=lambda r: (r.request.scene, len(r.target.blocks)))
    results = {}
    for version, name in [("M1", "reference"), ("M2", "default")]:
        model.set_adapter(name)
        model.requires_grad_(False).eval()
        outputs = []
        for i in range(0, len(rows), 10):
            batch = rows[i : i + 10]
            features = [inputs(tok, r.request, body.PROTOCOL) for r in batch]
            width = max(len(ids) for _, _, ids in features)
            x = torch.tensor(
                [[tok.pad_token_id] * (width - len(ids)) + ids for _, _, ids in features],
                device=model.device,
            )
            with torch.inference_mode():
                ys = model.generate(
                    input_ids=x,
                    attention_mask=x.ne(tok.pad_token_id),
                    max_new_tokens=min(384, budget - width),
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tok.pad_token_id,
                    **body.decoding(width),
                )
            for r, (base, _, _), y in zip(batch, features, ys[:, width:].tolist()):
                eos = tok.eos_token_id in y
                if eos:
                    y = y[: y.index(tok.eos_token_id) + 1]
                raw = tok.decode(y, skip_special_tokens=True)
                strict, error = inspect(r, base, raw)
                outputs.append(
                    dict(
                        id=r.id,
                        scene=r.request.scene,
                        brief=r.request.brief,
                        raw=raw,
                        strict=strict,
                        error=error,
                        tokens=len(y),
                        eos=eos,
                    )
                )
            print(version, len(outputs), sum(not o["error"] for o in outputs), flush=True)
        results[version] = outputs
        write(run / (version + "-fresh.jsonl"), outputs)
    blind = []
    rng = random.SystemRandom()
    for a, b in zip(results["M1"], results["M2"]):
        assert a["id"] == b["id"]
        pair = [a["raw"], b["raw"]]
        if rng.randrange(2):
            pair.reverse()
        blind.append(dict(id=a["id"], brief=a["brief"], left=pair[0], right=pair[1]))
    rng.shuffle(blind)
    write(run / "fresh-blind.jsonl", blind)


if __name__ == "__main__":
    evaluate()
