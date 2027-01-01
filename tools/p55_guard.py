"""Recheck the looping high-rate validation probe, without retraining."""

import json
from promptcraft.paths import LOCAL, offline
from promptcraft.core.models import Request
from promptcraft.data import body
from promptcraft.data.pipeline import read, digest
from promptcraft.training.bench import dump
from promptcraft.generators.runtime import tokenizer, load_base


def main():
    offline()
    import torch
    from peft import PeftModel
    from promptcraft.training.dataset import snapshot
    from promptcraft.training.validation import inputs

    run = LOCAL / "runs/p55-mix"
    info = snapshot(LOCAL / "snapshots/expanded", "qwen4")
    log = json.loads((run / "metrics.json").read_text("utf8"))
    assert (
        log["data"] == info and digest(run / "adapter/adapter_model.safetensors") == log["weights"]
    )
    tok = tokenizer("qwen4")
    base, _ = load_base("qwen4")
    model = PeftModel.from_pretrained(base, run / "adapter", local_files_only=True).eval()
    results = []
    for p in read(run / "M1.jsonl"):
        req = Request.model_validate(p["request"])
        b, _, ids = inputs(tok, req, body.PROTOCOL)
        assert ids == p["ids"]
        x = torch.tensor([ids], device=model.device)
        with torch.inference_mode():
            y = model.generate(
                input_ids=x,
                attention_mask=torch.ones_like(x),
                use_cache=True,
                max_new_tokens=info["budget"] - len(ids),
                do_sample=False,
                pad_token_id=tok.eos_token_id,
                **body.decoding(len(ids)),
            )[0, len(ids) :].tolist()
        raw = tok.decode(y, skip_special_tokens=True)
        error = ""
        try:
            body.restore(req, b, raw)
        except ValueError as e:
            error = str(e)
        results.append(dict(id=p["id"], before=p["tokens"], after=len(y), error=error, raw=raw))
        print(p["id"], p["tokens"], len(y), error, flush=True)
    dump(run / "guard.json", results)


if __name__ == "__main__":
    main()
