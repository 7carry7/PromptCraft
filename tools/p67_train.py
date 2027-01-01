"""P6.7 one-epoch continuation, fixed 25-step budget per stage."""

import json, sys, subprocess
from argparse import Namespace
from p66_data import (
    verify as check66,
    root as cf,
    snap,
    paths,
    runs,
    LOCAL,
    offline,
    parent,
    digest,
    read,
    write,
)
from p66_train import metrics as previous

root = LOCAL / "p67"
grid = {"lr10": 1e-5, "lr5": 5e-6, "varied": 1e-5, "replay": 1e-5, "both": 1e-5}


def folder(k):
    return paths[k] if k in paths else runs / ("p67-" + k)


def data(k):
    if k == "mixed67":
        return snap["dpo"]
    return snap["sft"] if k in ("lr10", "lr5") else LOCAL / "snapshots" / ("p67-" + k)


def selected():
    (config,) = read(root / "selection.json")
    k = config["best"]
    assert k in grid and metrics(k)["weights"] == config["weights"][k]
    return k


def metrics(k):
    if k in paths:
        return previous(k)
    p = folder(k)
    m = json.loads((p / "metrics.json").read_text("utf8"))
    assert (
        m["status"] == "passed" and m["steps"] == 25 and m["reload"] and m["protocol"] == "body-v1"
    )
    assert m["parent"] == (metrics(selected())["weights"] if k == "mixed67" else parent)
    assert (
        m["weights"]
        == digest(p / "adapter/adapter_model.safetensors")
        == digest(p / "checkpoint-25/adapter_model.safetensors")
    )
    assert m["data"] == json.loads((data(k) / "manifest.json").read_text("utf8"))
    if k == "mixed67":
        assert m["initial"]["reference"] == m["reference_after"] and m["dpo"]["beta"] == 0.2
    else:
        assert m["sft_lr"] == grid[k]
    return m


def fit(k):
    from promptcraft.training.runner import train

    dpo = k == "mixed67"
    if k not in ("lr10", "lr5"):
        from p67_data import verify

        verify()
    train(
        Namespace(
            stage="dpo" if dpo else "sft",
            base="qwen4",
            sft=folder(selected()) if dpo else None,
            init_sft=None if dpo else paths["M1"],
            sft_lr=None if dpo else grid[k],
            dpo_beta=0.2 if dpo else None,
            output=folder(k),
            snapshot=data(k),
            resume=None,
            overfit=False,
            body_only=True,
            probe_per_scene=1,
            counterfactual=dpo,
        )
    )
    metrics(k)


if __name__ == "__main__":
    offline()
    check66()
    if len(sys.argv) == 2:
        fit(sys.argv[1])
    else:
        for k in sys.argv[1:] or grid:
            if not folder(k).exists():
                subprocess.run([sys.executable, "-u", __file__, k], check=True)
            metrics(k)
            print("verified", k, flush=True)
