from pathlib import Path
from .paths import LOCAL


def options(cmds):
    for name in ("train", "verify-reload", "candidates", "preferences"):
        p = cmds.add_parser(name)
        if name == "train":
            p.add_argument("stage", choices=["sft", "dpo"])
            p.add_argument("--snapshot", type=Path, required=True)
            p.add_argument("--sft", type=Path)
            p.add_argument("--init-sft", type=Path, help="以已有 M1 为初始权重继续 SFT 一轮")
            p.add_argument("--counterfactual", action="store_true", help="验证合成反向配对后进行正文 DPO")
            p.add_argument("--resume", type=Path)
            p.add_argument("--overfit", action="store_true")
            p.add_argument("--body-only", action="store_true", help="仅监督按编号输出的正文")
            p.add_argument("--sft-lr", type=float, help="SFT 初始学习率")
            p.add_argument("--dpo-lr", type=float)
            p.add_argument("--dpo-beta", type=float)
            p.add_argument("--dpo-epochs", type=int, help="按指定轮数训练，导出末轮用于对照")
            p.add_argument(
                "--probe-per-scene", type=int, help="仅限制生成与重载探针，不影响全量验证损失"
            )
            p.add_argument("--base", choices=["qwen4", "qwen17"], default="qwen4")
        else:
            p.add_argument("input", type=Path)
            if name == "candidates":
                p.add_argument("--sft", type=Path, required=True)
        if name != "verify-reload":
            p.add_argument("--output", type=Path, required=True)
    for name, actions in (
        ("data", "check split export inspect verify history"),
        ("eval", "run blind report replay"),
        ("bench", ""),
    ):
        p = cmds.add_parser(name)
        if actions:
            p.add_argument("action", choices=actions.split())
            p.add_argument("input", type=Path, nargs="?")
            p.add_argument("--other", type=Path)
            p.add_argument("--output", type=Path)
            p.add_argument("--id")
            p.add_argument("--seed", type=int, default=42)
            p.add_argument("--tokenize", action="store_true")
            p.add_argument("--version", choices=["B1", "B2", "M1", "M2", "mock"], default="B1")
        else:
            p.add_argument("--lengths", nargs="+", type=int, default=[512, 1024, 1536, 2048])
            p.add_argument("--rank", type=int, default=8)
            p.add_argument("--fp16", action="store_true")
            p.add_argument("--snapshot", type=Path)
            p.add_argument("--steps", type=int, default=10)
        p.add_argument("--base", choices=["qwen4", "qwen17"], default="qwen4")
        p.add_argument("--budget", type=int, default=4096)


def dispatch(a):
    from .data.pipeline import (
        Sample,
        assign,
        audit,
        compact,
        export,
        history_rows,
        inspect,
        read,
        verify,
        write,
    )
    from .storage.store import Store

    if a.cmd in ("train", "verify-reload"):
        from .training.runner import train, reload_check

        return train(a) if a.cmd == "train" else reload_check(a.input)
    if a.cmd in ("candidates", "preferences"):
        from .training.preferences import candidates, preferences

        return candidates(a) if a.cmd == "candidates" else preferences(a.input, a.output)
    if a.cmd == "bench":
        from .training.bench import run

        return run(a)
    act = a.action
    if not a.input and act != "history":
        raise ValueError("请提供输入路径")
    if act not in ("report", "check", "verify") and not a.output:
        raise ValueError("请指定 --output 新路径")
    if a.cmd == "eval":
        from .evaluation.suite import run, blind, report

        if act == "blind":
            if not a.other:
                raise ValueError("请指定 --other")
            blind(a.input, a.other, a.output)
        elif act == "report":
            print(compact(report(a.input)))
        else:
            if act == "replay" and not a.id:
                raise ValueError("请指定 --id")
            results = list(run(a.input, a.version, a.base, a.budget, a.id))
            if not results:
                raise ValueError("未找到样本")
            write(a.output, results)
        return 0
    store = Store(LOCAL / "promptcraft.sqlite3")
    if act == "history":
        write(a.output, history_rows(store))
    elif act == "verify":
        print(compact(verify(a.input, store)))
    elif act == "inspect":
        from .generators.runtime import tokenizer

        rows = inspect(a.input, tokenizer(a.base), a.budget, store)
        write(a.output, rows)
        print(
            compact(
                dict(
                    total=len(rows),
                    over=sum(r["over"] for r in rows),
                    max=max(r["length"] for r in rows),
                )
            )
        )
    else:
        rows = [Sample.model_validate(x) for x in read(a.input)]
        if act == "split":
            assign(rows, a.seed)
        report = audit(rows)
        print(compact(report))
        if report["errors"]:
            return 2
        if act == "split":
            write(a.output, (s.model_dump(mode="json", by_alias=True) for s in rows))
        if act == "export":
            if a.tokenize:
                from .generators.runtime import tokenizer, identity

                manifest = export(
                    rows, a.output, store, tokenizer(a.base), a.budget, identity(a.base)
                )
            else:
                manifest = export(rows, a.output, store)
            print(compact(manifest))
    return 0
