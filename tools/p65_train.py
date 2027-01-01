"""Run matched one-factor DPO experiments. Never select on test generations."""

import json
import sys
from argparse import Namespace
from p65_data import (
    offline,
    grid,
    snapshot,
    sft,
    runs,
    root,
    verify,
    read,
    write,
    digest,
    parent,
    LOCAL,
)
from promptcraft.data import body


def path(name):
    return runs / ("p6-fresh" if name == "old" else "p65-" + name)


def metrics(name):
    folder = path(name)
    log = json.loads((folder / "metrics.json").read_text("utf8"))
    if (
        log["status"] != "passed"
        or log["parent"] != parent
        or log["protocol"] != body.PROTOCOL
        or log["weights"] != digest(folder / "adapter/adapter_model.safetensors")
        or log["initial"]["reference"] != log["reference_after"]
        or not log["reload"]
    ):
        raise ValueError(name)
    if name != "old":
        assert log["dpo"] == dict(zip(("lr", "beta", "epochs"), grid[name]))
        assert log["steps"] == log["export_step"] == 21 * grid[name][2]
        assert log["weights"] == digest(folder / f"checkpoint-{log['steps']}/adapter_model.safetensors")
        assert log["data"]["hashes"]["train-dpo.jsonl"] == digest(snapshot / "train-dpo.jsonl")
    assert log["data"]["hashes"]["validation-dpo.jsonl"] == digest(
        snapshot / "validation-dpo.jsonl"
    )
    return log


def final_eval(log):
    return [e for e in log["history"] if "eval_loss" in e][-1]


def select():
    verify()
    records = {k: metrics(k) for k in ["old", *grid]}

    def rank(k):
        e = final_eval(records[k])
        return e["eval_rewards/accuracies"], e["eval_rewards/margins"] / grid[k][1]

    chosen = max(grid, key=rank)
    selection = dict(
        chosen=chosen,
        weights={k: m["weights"] for k, m in records.items()},
        ranks={k: list(rank(k)) for k in grid},
    )
    dest = root / "selection.json"
    if not dest.exists():
        write(dest, [selection])
    assert read(dest) == [selection]
    print(selection, flush=True)
    return chosen


def fit(name):
    from promptcraft.training.runner import train

    lr, beta, epochs = grid[name]
    train(
        Namespace(
            stage="dpo",
            snapshot=snapshot,
            base="qwen4",
            output=path(name),
            sft=sft,
            overfit=False,
            resume=None,
            probe_per_scene=1,
            body_only=True,
            dpo_lr=lr,
            dpo_beta=beta,
            dpo_epochs=epochs,
        )
    )
    print(name, final_eval(metrics(name)), flush=True)


if __name__ == "__main__":
    offline()
    verify()
    assert digest(snapshot / "validation-dpo.jsonl") == digest(
        LOCAL / "snapshots/p6-fresh/validation-dpo.jsonl"
    )
    if len(sys.argv) > 1:
        fit(sys.argv[1])
    else:
        import subprocess

        for name in grid:
            if not path(name).exists():
                subprocess.run([sys.executable, "-u", __file__, name], check=True)
            metrics(name)
        select()
