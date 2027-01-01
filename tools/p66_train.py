"""Three controlled training paths with matched data and initial M1."""

import sys, subprocess, json
from argparse import Namespace
from p66_data import paths, verify, snap, digest, offline, parent, body


def metrics(k):
    p = paths[k]
    m = json.loads((p / "metrics.json").read_text("utf8"))
    assert m["status"] == "passed" and m["reload"] and m["protocol"] == body.PROTOCOL
    assert digest(p / "adapter/adapter_model.safetensors") == m["weights"]
    if k in ("sft", "dpo", "mixed"):
        assert m["parent"] == (metrics("sft")["weights"] if k == "mixed" else parent)
        assert m["steps"] == 25 and m["weights"] == digest(
            p / "checkpoint-25/adapter_model.safetensors"
        )
        assert m["data"] == json.loads((snap[m["stage"]] / "manifest.json").read_text("utf8"))
        if k != "sft":
            assert m["initial"]["reference"] == m["reference_after"] and m["counterfactual"]
    return m


def fit(k):
    from promptcraft.training.runner import train

    stage = "sft" if k == "sft" else "dpo"
    base = paths["sft" if k == "mixed" else "M1"]
    train(
        Namespace(
            stage=stage,
            base="qwen4",
            sft=base if stage == "dpo" else None,
            init_sft=base if stage == "sft" else None,
            sft_lr=5e-5 if stage == "sft" else None,
            dpo_beta=0.2 if stage == "dpo" else None,
            output=paths[k],
            snapshot=snap[stage],
            resume=None,
            overfit=False,
            body_only=True,
            probe_per_scene=1,
            counterfactual=stage == "dpo",
        )
    )
    metrics(k)


if __name__ == "__main__":
    offline()
    verify()
    if len(sys.argv) > 1:
        fit(sys.argv[1])
    else:
        for k in ("sft", "dpo", "mixed"):
            if not paths[k].exists():
                subprocess.run([sys.executable, "-u", __file__, k], check=True)
            metrics(k)
            print(k, "passed", flush=True)
