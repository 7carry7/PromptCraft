"""Blind alternatives for one editable block. Fixed surrounding structure and constraints."""

import argparse
import random
from promptcraft.paths import LOCAL, offline
from promptcraft.core.models import render
from promptcraft.core.engine import generate
from promptcraft.data.chat import selected, encode
from promptcraft.data.pipeline import Sample, read, write, digest, dialogs, audit
from promptcraft.training.dataset import snapshot
from promptcraft.generators.runtime import tokenizer, load_base


def prepare(tok, r, supplement=False):
    base = generate(r.request)
    block = selected(r.request, base)[0]
    head = (
        "请仅依据已有材料，"
        if r.request.scene == "ppt"
        else f"{block.duration_s:g} 秒。" + "。".join(base.protected) + "。"
    )
    if supplement:
        head += "本页用" if r.request.scene == "ppt" else "画面中，"
    value = r.target.model_copy(deep=True)
    b = next(b for b in value.blocks if b.id == block.id)
    b.text = head + "__FILL__"
    copy = r.model_copy(update={"target": value})
    row = dialogs(copy)
    prefix = row["completion"][0]["content"].split("__FILL__")[0]
    return encode(tok, row["prompt"]) + tok.encode(prefix, add_special_tokens=False), value


def run(supplement):
    offline()
    import torch
    from peft import PeftModel
    from promptcraft.training.preference_trainer import source

    path = LOCAL / "snapshots/expanded"
    snapshot(path, "qwen4")
    rows = [
        Sample.model_validate(x) for x in read(LOCAL / "expanded.jsonl") if x["split"] != "test"
    ]
    for split in ("train", "validation"):
        assert [dialogs(x) for x in rows if x.split == split] == read(path / (split + "-sft.jsonl"))
    run = LOCAL / "runs/large-mix"
    root = source(run, "qwen4", [])
    out = LOCAL / "runs/large-pairs"
    if supplement:
        missing = {x["id"] for x in read(out / "excluded.jsonl")}
        rows = [r for r in rows if r.id in missing]
        out = out / "supplement"
    out.mkdir()
    tok = tokenizer("qwen4")
    end_ids = [tok.eos_token_id] + [
        i
        for token, i in tok.get_vocab().items()
        if tok.convert_tokens_to_string([token]).startswith("。")
    ]
    base, _ = load_base("qwen4")
    model = PeftModel.from_pretrained(base, root, local_files_only=True).eval()
    torch.manual_seed(42)
    rng = random.SystemRandom()
    features = [(*prepare(tok, r, supplement), r) for r in rows]
    features.sort(key=lambda x: len(x[0]))
    sheet, private, excluded = [], [], []
    for start in range(0, len(rows), 4):
        part = features[start : start + 4]
        width = max(len(x[0]) for x in part)
        x = torch.tensor(
            [[tok.pad_token_id] * (width - len(ids)) + ids for ids, _, _ in part],
            device=model.device,
        )
        with torch.inference_mode():
            y = model.generate(
                input_ids=x,
                attention_mask=x.ne(tok.pad_token_id),
                use_cache=True,
                do_sample=True,
                temperature=0.95,
                top_p=0.95,
                num_return_sequences=3,
                eos_token_id=end_ids,
                pad_token_id=tok.pad_token_id,
                max_new_tokens=min(64, 1024 - width),
            )
        for i, (_, skel, r) in enumerate(part):
            pair = []
            for z in y[3 * i : 3 * i + 3, width:]:
                s = tok.decode(z, skip_special_tokens=True)
                # Only complete sentences before the first JSON field boundary.
                if "。" not in s.split('"')[0]:
                    continue
                s = s.split("。")[0].strip()
                if len(s) < 5 or any(c in s for c in "{}[]\\") or any(s == p[0] for p in pair):
                    continue
                alt = skel.model_copy(deep=True)
                for b in alt.blocks:
                    b.text = b.text.replace("__FILL__", s + "。")
                if audit([r.model_copy(update={"target": alt})])["errors"]:
                    continue
                pair.append((s, alt))
                if len(pair) == 2:
                    break
            if len(pair) != 2 or pair[0][0] == pair[1][0]:
                excluded.append({"id": r.id})
                continue
            rng.shuffle(pair)
            r.id = "dual-" + r.id
            r.tags.append("supplement" if supplement else "first-pass")
            r.target, r.rejected = pair[0][1], pair[1][1]
            r.template = "M1-" + digest(root / "adapter_model.safetensors")
            r.reviewed = False
            private.append(r.model_dump(mode="json", by_alias=True))
            sheet.append(
                dict(
                    id=r.id,
                    request=r.request.model_dump(mode="json", by_alias=True),
                    left=render(r.target),
                    right=render(r.rejected),
                    vote="",
                    kind="text",
                    reason="",
                    reviewed=False,
                    differences=[a for a, _ in pair],
                )
            )
        print(start + len(part), len(sheet), flush=True)
    rng.shuffle(sheet)
    write(out / "private/pairs.jsonl", private)
    write(out / "review.jsonl", sheet)
    write(out / "excluded.jsonl", excluded)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--supplement", action="store_true")
    run(parser.parse_args().supplement)
