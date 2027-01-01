import json
import random
from ..core.models import render
from ..paths import LOCAL
from ..storage.store import Store
from ..data.chat import merge, compact
from ..data import body
from ..data.pipeline import Sample, read, write, digest, audit


def candidates(a):
    import torch
    from peft import PeftModel
    from .preference_trainer import source
    from .validation import inputs
    from ..generators.runtime import tokenizer, load_base

    log = json.loads((a.sft / "metrics.json").read_text("utf8"))
    key = log["base"]
    parent = source(a.sft, key, [])
    rows = [Sample.model_validate(r) for r in read(a.input)]
    store = Store(LOCAL / "promptcraft.sqlite3")
    allowed = {r["id"] for r in store.history(training=True)}
    if (
        not rows
        or audit(rows)["errors"]
        or any(
            r.split not in ("train", "validation")
            or r.deleted
            or not r.redacted
            or not r.authorized
            or (r.source == "history" or r.history_id)
            and r.history_id not in allowed
            for r in rows
        )
    ):
        raise ValueError("请检查分组、脱敏和当前训练授权")
    a.output.mkdir(parents=True)
    store.register(a.output, {r.history_id for r in rows if r.history_id})
    tok = tokenizer(key)
    base, _ = load_base(key)
    model = PeftModel.from_pretrained(base, parent, local_files_only=True).eval()
    torch.manual_seed(42)
    rng = random.SystemRandom()
    sheet, private, excluded = [], [], []
    budget = log["data"]["budget"]
    body_only = log.get("protocol") == body.PROTOCOL
    size = getattr(a, "batch", 4)
    for start in range(0, len(rows), size):
        group = rows[start : start + size]
        features = [inputs(tok, r.request, log.get("protocol")) for r in group]
        width = max(len(x[2]) for x in features)
        if width >= budget:
            raise ValueError("候选超预算")
        x = torch.tensor(
            [[tok.pad_token_id] * (width - len(ids)) + ids for _, _, ids in features],
            device=model.device,
        )
        with torch.inference_mode():
            ys = model.generate(
                input_ids=x,
                attention_mask=x.ne(tok.pad_token_id),
                do_sample=True,
                temperature=0.8,
                top_p=0.9,
                num_return_sequences=2,
                use_cache=True,
                max_new_tokens=min(getattr(a, "limit", 2048), budget - width),
                pad_token_id=tok.pad_token_id,
                **(body.decoding(width) if body_only else {}),
            )
        for i, (r, (template, prefix, _)) in enumerate(zip(group, features)):
            pair = []
            try:
                for y in ys[2 * i : 2 * i + 2]:
                    raw = prefix + tok.decode(y[width:], skip_special_tokens=True)
                    result = (
                        body.restore(r.request, template, raw, allow_wrapper=True)
                        if log.get("protocol") == body.PROTOCOL
                        else merge(r.request, template, json.loads(raw))
                    )
                    pair.append(result)
                if render(pair[0]) == render(pair[1]):
                    raise ValueError("相同正文")
            except (ValueError, TypeError, KeyError) as exc:
                excluded.append(dict(id=r.id, error=str(exc)))
                continue
            rng.shuffle(pair)
            r.template = "M1-" + digest(parent / "adapter_model.safetensors")
            r.target, r.rejected = pair
            r.reviewed = False
            private.append(r.model_dump(mode="json", by_alias=True))
            sheet.append(
                dict(
                    id=r.id,
                    request=r.request.model_dump(mode="json", by_alias=True),
                    left=render(pair[0]),
                    right=render(pair[1]),
                    vote="",
                    reason="",
                    kind="text",
                    reviewed=False,
                )
            )
        print(start + len(group), len(sheet), flush=True)
    rng.shuffle(sheet)
    write(a.output / "private/pairs.jsonl", private)
    write(a.output / "review.jsonl", sheet)
    write(a.output / "excluded.jsonl", excluded)


def preferences(path, output):
    if (path / "DISABLED").exists():
        raise ValueError("偏好队列已停用")
    rows = read(path / "private/pairs.jsonl")
    pairs = {r["id"]: Sample.model_validate(r) for r in rows}
    votes = read(path / "review.jsonl")
    if len(pairs) != len(rows) or len(votes) != len(rows) or {v["id"] for v in votes} != set(pairs):
        raise ValueError("重复或缺少评审")
    accepted = []
    for v in votes:
        r = pairs[v["id"]]
        if (
            r.request.model_dump(mode="json", by_alias=True) != v["request"]
            or render(r.target) != v["left"]
            or render(r.rejected) != v["right"]
        ):
            raise ValueError(r.id + " 输入或正文已变，需重新生成")
        if v["reviewed"] is not True:
            continue
        if (
            v["vote"] not in ("left", "right", "tie", "neither")
            or v["kind"] not in ("text", "product")
            or not v["reason"].strip()
        ):
            raise ValueError(r.id + " 缺少有效结论")
        if v["vote"] in ("tie", "neither"):
            continue
        if v["vote"] == "right":
            r.target, r.rejected = r.rejected, r.target
        r.reviewed = True
        r.tags.append("preference-" + v["kind"])
        r.reason = v["reason"]
        accepted.append(r)
    report = audit(accepted)
    if report["errors"]:
        raise ValueError(compact(report))
    print(compact(dict(accepted=len(accepted), excluded=len(rows) - len(accepted))))
    write(output, [r.model_dump(mode="json", by_alias=True) for r in accepted])
