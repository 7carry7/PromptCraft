"""Lock validation selection, reload adapters and anonymize unique test outputs."""

import random
from p65_data import verify, offline, root, read, write, Sample, sft, decode
from p65_train import select, path
from p65_data import grid
from p65_probe import score


def versions(chosen):
    return list(dict.fromkeys(["M1", "old", "quality", chosen]))


def compare():
    offline()
    verify()
    names = versions(select())
    from promptcraft.generators.runtime import load_base, tokenizer
    from promptcraft.training.preference_trainer import source
    from promptcraft.training.validation import verify_outputs
    from peft import PeftModel

    key = "qwen4"
    tok = tokenizer(key)
    model = PeftModel.from_pretrained(
        load_base(key)[0], source(sft, key, []), local_files_only=True
    ).eval()
    rows = [Sample.model_validate(r) for r in read(root / "test.jsonl")]
    by_id = {r.id: [] for r in rows}
    for name in dict.fromkeys([*names, *grid]):
        if name != "M1":
            model.load_adapter(path(name) / "adapter", name, local_files_only=True)
            model.set_adapter(name)
            model.requires_grad_(False).eval()
            verify_outputs(model, tok, path(name), 1024)
        score(model, tok, rows, name)
        if name not in names:
            continue
        file = root / (name + ".jsonl")
        if not file.exists():
            decode(model, tok, rows, name)
        results = read(file)
        assert [(r["id"], r["brief"]) for r in sorted(results, key=lambda r: r["id"])] == sorted(
            (r.id, r.request.brief) for r in rows
        )
        for r in results:
            if r["raw"] not in by_id[r["id"]]:
                by_id[r["id"]].append(r["raw"])
    rng = random.SystemRandom()
    rng.shuffle(rows)
    blind = []
    for r in rows:
        choices = by_id[r.id]
        rng.shuffle(choices)
        blind.append(dict(id=r.id, brief=r.request.brief, choices=choices))
    write(root / "blind.jsonl", blind)


if __name__ == "__main__":
    compare()
