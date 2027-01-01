import json
import math
import subprocess
import sys
from pathlib import Path

from ..data.pipeline import write, digest, read
from ..data.body import PROTOCOL
from ..generators.runtime import identity, load_base, tokenizer
from .bench import dump
from .dataset import snapshot, prepare, check_labels


def summary(out, log):
    mode = "过拟合" if log["overfit"] else log["stage"].upper()
    lines = [
        f"# {mode} 工程记录",
        "",
        f'{log["base"]} · {log.get("hardware","未加载")} · seed 42 · {log["status"]}',
    ]
    if log["status"] != "passed":
        lines.append(log.get("error", "未完成"))
    else:
        losses = [round(m["eval_loss"], 5) for m in log["history"] if "eval_loss" in m]
        lines += [
            f'优化 {log["steps"]} 步，LoRA 变化 L2 为 {log["change_l2"]:.5f}，峰值分配 {log["peak_mib"]} MiB。',
            f"逐轮损失 {losses}。重载解码一致。",
        ]
        if log["overfit"]:
            lines.append(f'同组 {log["formats"]} 条检查回答结构，不能推断泛化。')
        else:
            left, right = ("B2", "M1") if mode == "SFT" else ("M1", "M2")
            lines.append(
                f'训练 {len(log["train"]["lengths"])} 条，验证 {len(log["validation"]["lengths"])} 条。'
            )
            for key in (left, right):
                lines.append(
                    f'{key} 平均续写 {log[key]["mean_tokens"]:.2f} token，结构或约束错误编号 {log[key]["errors"]}。'
                )
            lines.append(
                f"固定解码比较 {left} 和 {right}。请复核 blind/review.jsonl，按场景记录理由后再决定是否启用。"
            )
        if mode == "DPO":
            lines.append("同一 M1 初始化策略与参考，参考参数和固定验证对的两侧对数概率未变。")
    (out / "summary.md").write_text("\n\n".join(lines), encoding="utf8")


def train(a):
    out = a.output.resolve()
    out.mkdir(parents=True)
    metrics = dict(
        status="started",
        stage=a.stage,
        base=a.base,
        overfit=a.overfit,
        snapshot=str(a.snapshot.resolve()),
        seed=42,
    )
    try:
        execute(a, out, metrics)
        metrics["status"] = "passed"
    except Exception as exc:
        metrics.update(status="failed", error=str(exc))
        raise
    finally:
        dump(out / "metrics.json", metrics)
        summary(out, metrics)
    print(out)


def dpo_settings(a):
    defaults = {"lr": 5e-6, "beta": 0.1, "epochs": 1}
    for key in defaults:
        value = getattr(a, "dpo_" + key, None)
        if value is not None:
            if a.stage != "dpo" or not math.isfinite(value) or value <= 0:
                raise ValueError("DPO 专用参数须为正有限值")
            if key == "epochs" and type(value) is not int:
                raise ValueError("轮数须为正整数")
            defaults[key] = value
    return defaults


def execute(a, out, log):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model
    from trl import SFTConfig, SFTTrainer, DPOConfig
    from transformers import set_seed

    dpo = a.stage == "dpo"
    init_sft = getattr(a, "init_sft", None)
    if init_sft and (dpo or a.overfit):
        raise ValueError("仅正式 SFT 支持从已有 M1 继续训练")
    options = dpo_settings(a)
    if dpo:
        log["dpo"] = options
    lr = getattr(a, "sft_lr", None)
    if lr is not None:
        if dpo or not math.isfinite(lr) or lr <= 0:
            raise ValueError("--sft-lr 仅适用于 SFT 且须为正有限值")
        log["sft_lr"] = lr
    body_only = getattr(a, "body_only", False)
    if getattr(a, "counterfactual", False) and not (dpo and body_only):
        raise ValueError("反事实模式仅支持正文 DPO")
    if body_only:
        if a.overfit:
            raise ValueError("完整格式过拟合探针使用原协议")
        log["protocol"] = PROTOCOL
    if dpo != bool(a.sft) or dpo and a.overfit:
        raise ValueError("仅 DPO 需要 --sft，过拟合仅用于 SFT")
    set_seed(42)
    tok = tokenizer(a.base)
    info = snapshot(a.snapshot, a.base)
    log.update(
        data=info,
        hardware=torch.cuda.get_device_name(),
        packages=subprocess.check_output(
            [sys.executable, "-m", "pip", "list", "--format=freeze"], text=True
        ).splitlines(),
    )
    data, meta, log["train"] = prepare(a.snapshot, info, tok, a.stage, "train", body_only)
    if not a.overfit and any("overfit-only" in m["tags"] for m in meta):
        raise ValueError("短格式工程探针不能进入正式训练")
    if a.overfit:
        if len(data) < 5:
            raise ValueError("过拟合检查至少需要五条")
        indices = sorted(range(len(data)), key=lambda i: len(data[i]["input_ids"]))[:5]
        data = [data[i] for i in indices]
        valid, cases = data, [meta[i] for i in indices]
        log["train"] = {"ids": [m["id"] for m in cases]}
    else:
        valid, cases, log["validation"] = prepare(
            a.snapshot, info, tok, a.stage, "validation", body_only
        )
        if {m["group_id"] for m in meta} & {m["group_id"] for m in cases}:
            raise ValueError("训练与验证同组")
    if dpo:
        from .preference_trainer import PairTrainer, source, probe

        if getattr(a, "counterfactual", False):
            from .dataset import check_counterfactual

            check_counterfactual(a.snapshot, meta + cases)
            log["counterfactual"] = True
        parent = source(
            a.sft, a.base, meta + cases, counterfactual=log.get("counterfactual", False)
        )
        if json.loads((parent / "manifest.json").read_text("utf8")).get("protocol") != log.get(
            "protocol"
        ):
            raise ValueError("DPO 与参考适配器的正文协议不一致")
        log.update(sft=str(a.sft.resolve()), parent=digest(parent / "adapter_model.safetensors"))
    elif init_sft:
        from .preference_trainer import source

        parent = source(init_sft, a.base, [])
        previous = json.loads((init_sft / "metrics.json").read_text("utf8"))
        groups = {
            r["group_id"]: r["split"] for r in read(Path(previous["snapshot"]) / "metadata.jsonl")
        }
        if any(groups.get(r["group_id"], r["split"]) != r["split"] for r in meta + cases):
            raise ValueError("续训样本与初始 SFT 跨集")
        prev = json.loads((parent / "manifest.json").read_text("utf8"))
        if prev.get("protocol") != log.get("protocol"):
            raise ValueError("续训协议不一致")
        log.update(
            init_sft=str(init_sft.resolve()), parent=digest(parent / "adapter_model.safetensors")
        )
    resume = None
    if a.resume:
        old = json.loads((a.resume.parent / "metrics.json").read_text("utf8"))
        if old.get("sft_lr") != lr:
            raise ValueError("恢复学习率不符")
        if dpo and old.get("dpo", {"lr": 5e-6, "beta": 0.1, "epochs": 1}) != options:
            raise ValueError("恢复 DPO 配置不符")
        if any(
            old.get(k) != log.get(k)
            for k in ("stage", "data", "overfit", "parent", "base", "protocol")
        ):
            raise ValueError("恢复配置不符")
        resume = str(a.resume.resolve())
        log["resume"] = resume
    base, dtype = load_base(a.base)
    base.config.use_cache = False
    common = dict(
        output_dir=str(out),
        seed=42,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=4 if dpo or init_sft else 1 if a.overfit else 8,
        num_train_epochs=options["epochs"] if dpo else 1 if init_sft else 6 if a.overfit else 2,
        learning_rate=lr or (options["lr"] if dpo else 3e-4 if a.overfit else 1e-4),
        warmup_ratio=0 if dpo or init_sft or a.overfit else 0.05,
        lr_scheduler_type="linear",
        max_grad_norm=1.0,
        optim="adamw_torch",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=dtype == torch.bfloat16,
        fp16=dtype == torch.float16,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        logging_steps=1,
        disable_tqdm=True,
        report_to="tensorboard",
        logging_dir=str(out / "events"),
        max_length=info["budget"],
        load_best_model_at_end=not (dpo and options["epochs"] > 1),
        metric_for_best_model="eval_loss",
        greater_is_better=False,
    )
    if dpo:
        model = PeftModel.from_pretrained(base, parent, is_trainable=True, local_files_only=True)
        model.load_adapter(parent, "reference", is_trainable=False, local_files_only=True)
        model.set_adapter("default")
        config = DPOConfig(
            **common,
            beta=options["beta"],
            loss_type="sigmoid",
            model_adapter_name="default",
            ref_adapter_name="reference",
            precompute_ref_log_probs=False,
        )
        cls = PairTrainer
    else:
        model = (
            PeftModel.from_pretrained(base, parent, is_trainable=True, local_files_only=True)
            if init_sft
            else get_peft_model(
                base,
                LoraConfig(
                    task_type="CAUSAL_LM",
                    r=8,
                    lora_alpha=16,
                    lora_dropout=0.05,
                    target_modules=["q_proj", "v_proj"],
                    bias="none",
                ),
            )
        )
        config = SFTConfig(
            **common,
            completion_only_loss=True,
            packing=False,
            dataset_kwargs={"skip_prepare_dataset": True},
        )
        cls = SFTTrainer
    dump(out / "config.json", config.to_dict())
    trainer = cls(
        model=model,
        args=config,
        processing_class=tok,
        train_dataset=Dataset.from_list(data),
        eval_dataset=Dataset.from_list(valid),
    )
    params = {k: v for k, v in model.named_parameters() if v.requires_grad}
    if not params or any("lora_" not in k or ".default." not in k for k in params):
        raise ValueError("基座或参考未冻结")
    # Keep master weights in FP32 for small updates and consistent PEFT inference.
    for v in params.values():
        v.data = v.data.float()
    before = {k: v.detach().cpu().clone() for k, v in params.items()}
    log["trainable"], log["total"] = model.get_nb_trainable_parameters()
    if dpo:
        ref = probe(trainer, parent, log)
    else:
        write(out / "labels.jsonl", check_labels(trainer, tok, data + valid))
    if a.overfit:
        log["initial_loss"] = trainer.evaluate()["eval_loss"]
    dump(out / "metrics.json", log)
    trainer.train(resume_from_checkpoint=resume)
    # Restore the same forward precision as before Trainer prepared the model.
    trainer.accelerator.unwrap_model(model, keep_fp32_wrapper=False)
    log.update(
        history=trainer.state.log_history,
        steps=trainer.state.global_step,
        best=trainer.state.best_model_checkpoint,
        peak_mib=torch.cuda.max_memory_allocated() // 2**20,
    )
    change = sum((v.detach().cpu() - before[k]).square().sum().item() for k, v in params.items())
    log["change_l2"] = math.sqrt(change)
    if not math.isfinite(change) or change <= 0 or not math.isfinite(trainer.state.best_metric):
        raise ValueError("未有效更新")
    if a.overfit and trainer.state.best_metric >= log["initial_loss"]:
        raise ValueError("损失未下降")
    if dpo:
        probe(trainer, parent, log, ref)
        log["export_step"] = trainer.state.global_step
    model.eval()
    model.gradient_checkpointing_disable()
    dest = out / "adapter"
    model.save_pretrained(dest, selected_adapters=["default"], save_embedding_layers=False)
    manifest = {**identity(a.base), "version": "M2" if dpo else "M1"}
    if body_only:
        manifest["protocol"] = PROTOCOL
    dump(dest / "manifest.json", manifest)
    log["weights"] = digest(dest / "adapter_model.safetensors")
    dump(out / "metrics.json", log)
    from .validation import compare

    if a.probe_per_scene and not a.overfit:
        cases = [
            m
            for scene in sorted({m["scene"] for m in cases})
            for m in [x for x in cases if x["scene"] == scene][: a.probe_per_scene]
        ]
        log["generation_subset"] = [m["id"] for m in cases]
    compare(model, tok, cases, valid, out, log)


def reload_check(path):
    from .validation import verify_run

    verify_run(path)
