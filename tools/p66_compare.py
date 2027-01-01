"""Use identical decoding for the paired challenge and a frozen historical replay."""

import json
import random
from p66_data import root, paths, verify, read, write, prior, Sample, offline, digest
from p66_train import metrics
from p65_data import decode

legacy = {"M1": "M1", "P6": "old", "P65": "beta"}


def load_set(name):
    folder = root if name == "pairs" else prior
    return [Sample.model_validate(r) for r in read(folder / "test.jsonl")]


def file(name, k):
    if name == "replay" and k in legacy:
        return prior / (legacy[k] + ".jsonl")
    return root / (name + "-" + k + ".jsonl")


def outputs(name, k):
    data = read(file(name, k))
    rows = load_set(name)
    assert len(data) == len(rows) == 40 and {r["id"]: r["brief"] for r in data} == {
        r.id: r.request.brief for r in rows
    }
    return {r["id"]: r for r in data}


def anonymize(name):
    rng = random.SystemRandom()
    rows = load_set(name)
    versions = {k: outputs(name, k) for k in paths}
    rng.shuffle(rows)
    sheet = []
    for r in rows:
        choices = list(dict.fromkeys(v[r.id]["raw"] for v in versions.values()))
        rng.shuffle(choices)
        sheet.append(dict(id=r.id, brief=r.request.brief, choices=choices))
    write(root / (name + "-blind.jsonl"), sheet)


def compare():
    offline()
    verify()
    from peft import PeftModel
    from promptcraft.training.validation import verify_outputs
    from promptcraft.generators.runtime import tokenizer, load_base

    logs = {k: metrics(k) for k in paths}
    (old,) = read(prior / "selection.json")
    assert all(logs[k]["weights"] == old["weights"][legacy[k]] for k in ("P6", "P65"))
    (prev,) = read(prior / "plan.json")
    assert digest(prior / "test.jsonl") == prev["hashes"]["test.jsonl"]
    run = root / "models.json"
    config = dict(
        weights={k: m["weights"] for k, m in logs.items()},
        replay={k: digest(file("replay", k)) for k in legacy},
        batch=20,
        limit=320,
    )
    if not run.exists():
        write(run, [config])
    assert read(run) == [config]
    tok = tokenizer("qwen4")
    model = PeftModel.from_pretrained(
        load_base("qwen4")[0], paths["M1"] / "adapter", local_files_only=True
    )
    for k, p in paths.items():
        if k != "M1":
            model.load_adapter(p / "adapter", "model_" + k, local_files_only=True)
            model.set_adapter("model_" + k)
        model.requires_grad_(False).eval()
        if k not in legacy:
            verify_outputs(model, tok, p, 1024)
        for name in ("pairs", "replay"):
            if not file(name, k).exists():
                if name == "replay" and k in legacy:
                    raise ValueError("缺少原始回放")
                decode(
                    model,
                    tok,
                    load_set(name),
                    name + "-" + k,
                    dest=root,
                    batch=20 if name == "pairs" else 12,
                )
            outputs(name, k)
    for name in ("pairs", "replay"):
        if not (root / (name + "-blind.jsonl")).exists():
            anonymize(name)


if __name__ == "__main__":
    compare()
