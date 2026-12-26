"""Isolated NF4 smoke check. No checkpoints from this directory are daily adapters."""

import gc
import json
import math
import subprocess
import sys
import time
from datetime import datetime

from ..data.pipeline import read, verify
from ..data.chat import encode
from ..generators.runtime import identity, load_base, tokenizer, unload
from ..paths import LOCAL
from ..storage.store import Store


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")


def run(a):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from ..doctor import check

    unload()
    torch.manual_seed(42)
    out = LOCAL / "runs" / datetime.now().strftime("nf4-%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    print(out, flush=True)
    meta = dict(
        config={k: str(v) for k, v in vars(a).items()},
        doctor=check(True),
        rows=[],
        stage="init",
        packages=subprocess.check_output(
            [sys.executable, "-m", "pip", "list", "--format=freeze"], text=True
        ).splitlines(),
    )
    path = out / "metrics.json"
    dump(path, meta)
    try:
        meta.update(identity(a.base))
        tok = tokenizer(a.base)
        lengths = list(dict.fromkeys(a.lengths))
        if any(n < 16 or n > 8192 for n in lengths) or a.steps < 1:
            raise ValueError("长度须在 16–8192 之间且步数为正")
        samples = []
        if a.snapshot:
            store = Store(LOCAL / "promptcraft.sqlite3")
            meta["snapshot"] = verify(a.snapshot, store)
            if meta["snapshot"].get("tokenizer") not in (None, identity(a.base)):
                raise ValueError("快照分词器不同，请重新导出")
            for row in read(a.snapshot / "train-sft.jsonl"):
                samples.append(encode(tok, row["prompt"], row["completion"]))
            longest = max(len(s[0]) for s in samples)
            if longest <= max(lengths) and longest not in lengths:
                lengths.append(longest)
            meta["sample_tokens"] = sum(len(s[0]) for s in samples)
        meta["stage"] = "load"
        dump(path, meta)
        base, dtype = load_base(a.base, a.fp16)
        meta["dtype"] = str(dtype)
        base.config.use_cache = False
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model = get_peft_model(
            base,
            LoraConfig(
                task_type="CAUSAL_LM",
                r=a.rank,
                lora_alpha=2 * a.rank,
                lora_dropout=0.05,
                target_modules=["q_proj", "v_proj"],
                bias="none",
            ),
        )
        params = {k: v for k, v in model.named_parameters() if v.requires_grad}
        if not params or any("lora_" not in k for k in params):
            raise ValueError("基座未冻结")
        before = {k: v.detach().cpu().clone() for k, v in params.items()}
        meta["trainable"], meta["total"] = model.get_nb_trainable_parameters()
        optimizer = torch.optim.AdamW(params.values(), lr=1e-4)

        def measure(stage, n, steps):
            meta["stage"] = f"{stage}/{n}"
            dump(path, meta)
            model.train(stage == "train")
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            free = torch.cuda.mem_get_info()[0]
            valid = [s for s in samples if len(s[0]) <= n]
            row = dict(
                stage=stage,
                length=n,
                steps=0,
                batch=1,
                accumulation=1,
                excluded=len(samples) - len(valid),
                count=len(samples),
                truncated=0,
            )
            meta["rows"].append(row)
            tokens = 0
            torch.cuda.synchronize()
            start = time.perf_counter()
            try:
                for i in range(steps):
                    # Pad complete sequences to the measured shape, masking all padding.
                    if valid:
                        ids, labels = sorted(valid, key=lambda s: len(s[0]), reverse=True)[
                            i % len(valid)
                        ]
                        pad = n - len(ids)
                        x = torch.tensor([ids + [tok.pad_token_id] * pad], device="cuda")
                        y = torch.tensor([labels + [-100] * pad], device="cuda")
                        mask = torch.arange(n, device="cuda")[None, :] < len(ids)
                    else:
                        x = torch.randint(100, 10000, (1, n), device="cuda")
                        y = x.clone()
                        mask = torch.ones_like(x)
                    if stage == "generate":
                        with torch.inference_mode():
                            output = model.generate(
                                input_ids=x[:, : n - 8],
                                attention_mask=torch.ones_like(x[:, : n - 8]),
                                max_new_tokens=8,
                                min_new_tokens=8,
                                do_sample=False,
                                use_cache=True,
                                pad_token_id=tok.eos_token_id,
                            )
                            tokens += output.shape[1] - (n - 8)
                    else:
                        with torch.set_grad_enabled(stage == "train"):
                            loss = model(
                                input_ids=x, attention_mask=mask, labels=y, use_cache=False
                            ).loss
                        if not torch.isfinite(loss):
                            raise ValueError("非有限 loss")
                        row["loss"] = loss.item()
                        free = min(free, torch.cuda.mem_get_info()[0])
                        if stage == "train":
                            loss.backward()
                            row["grad_norm"] = torch.nn.utils.clip_grad_norm_(
                                list(params.values()), 1.0, error_if_nonfinite=True
                            ).item()
                            optimizer.step()
                            optimizer.zero_grad(set_to_none=True)
                        tokens += int(mask.sum())
                        del loss
                    row["steps"] += 1
                    free = min(free, torch.cuda.mem_get_info()[0])
            finally:
                torch.cuda.synchronize()
                row.update(
                    seconds=time.perf_counter() - start,
                    allocated_mib=torch.cuda.max_memory_allocated() // 2**20,
                    reserved_mib=torch.cuda.max_memory_reserved() // 2**20,
                    free_mib=free // 2**20,
                )
                row["tokens_s"] = tokens / row["seconds"]
                print(row, flush=True)
                dump(path, meta)

        for n in lengths:
            measure("train", n, a.steps if n == 512 else 1)
            measure("eval", n, 1)
            measure("generate", n, 1)
        meta["stage"] = "save"
        change = sum(
            (v.detach().cpu() - before[k]).float().square().sum().item() for k, v in params.items()
        )
        if not math.isfinite(change) or change <= 0:
            raise ValueError("LoRA 未有效更新")
        meta["change_l2"] = change**0.5
        probe = torch.tensor([[100, 200, 300, 400]], device="cuda")

        def scores(m):
            with torch.no_grad():
                return m.eval()(input_ids=probe).logits[:, -1].float().cpu()

        expected = scores(model)
        start = time.perf_counter()
        model.save_pretrained(out / "adapter", save_embedding_layers=False)
        meta["save_s"] = time.perf_counter() - start
        meta["stage"] = "reload"
        del model, optimizer, params, base
        gc.collect()
        torch.cuda.empty_cache()
        base, _ = load_base(a.base, a.fp16)
        base.config.use_cache = False
        restored = PeftModel.from_pretrained(base, out / "adapter", local_files_only=True)
        actual = scores(restored)
        meta["reload_max_abs"] = (actual - expected).abs().max().item()
        torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-3)
        meta["stage"] = "passed"
        return 0
    except Exception as exc:
        meta["error"] = f"{type(exc).__name__}: {exc}"
        print(meta["stage"], meta["error"], file=sys.stderr)
        return 1
    finally:
        dump(path, meta)
