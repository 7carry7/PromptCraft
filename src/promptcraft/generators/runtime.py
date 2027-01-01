"""Single resident model, local files only. Torch is optional for B1."""

import gc
import hashlib
import json
import threading
from pathlib import Path

from ..core.engine import generate
from ..data.chat import encode, merge, prompt
from ..data import body
from ..paths import LOCAL

MODELS = {"qwen4": "Qwen/Qwen3-4B-Instruct-2507", "qwen17": "Qwen/Qwen3-1.7B"}
LOCK = threading.RLock()
_active = None


def identity(key):
    root = LOCAL / "hf" / key
    if key not in MODELS or not (root / "tokenizer.json").exists():
        raise ValueError("未安装本地分词器")
    inventory = Path("locks") / (key + ".json")
    if not inventory.exists():
        raise ValueError("缺少基座文件清单")
    rows = json.loads(inventory.read_text("utf-8-sig"))
    hashes = {r["Name"]: r["Sha256"] for r in rows}
    for name in ("tokenizer.json", "tokenizer_config.json", "config.json"):
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != hashes[name]:
            raise ValueError("分词器或配置版本不符")
    return dict(
        base=MODELS[key],
        revision=hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
        tokenizer=hashes["tokenizer.json"],
    )


def tokenizer(key):
    identity(key)
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(LOCAL / "hf" / key, local_files_only=True)


def adapter_path(key, version):
    path = LOCAL / "adapters" / key / version
    info = json.loads((path / "manifest.json").read_text("utf8"))
    if not isinstance(info, dict):
        raise ValueError("适配器清单格式错误")
    if info.get("protocol") == body.PROTOCOL:
        info.pop("protocol")
    if (
        info != {**identity(key), "version": version}
        or not (path / "adapter_model.safetensors").exists()
    ):
        raise ValueError("适配器清单与当前基座或版本不匹配")
    config = json.loads((path / "adapter_config.json").read_text("utf8"))
    source = config.get("base_model_name_or_path", "")
    if source != MODELS[key] and Path(source).resolve() != (LOCAL / "hf" / key).resolve():
        raise ValueError("适配器记录的来源不匹配")
    return path


def load_base(key, fp16=False):
    identity(key)
    root = LOCAL / "hf" / key
    for row in json.loads((Path("locks") / (key + ".json")).read_text("utf-8-sig")):
        with (root / row["Name"]).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != row["Sha256"]:
                raise ValueError("权重校验失败")
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise ValueError("CUDA 不可用")
    if torch.cuda.mem_get_info()[0] < 3 * 2**30:
        raise ValueError("空闲显存不足 3 GiB，请先停止同卡推理或训练")
    dtype = torch.float16 if fp16 or not torch.cuda.is_bf16_supported() else torch.bfloat16
    config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        root, local_files_only=True, device_map={"": 0}, dtype=dtype, quantization_config=config
    )
    model.requires_grad_(False)
    return model, dtype


def unload():
    global _active
    if _active:
        _active = None
        gc.collect()
        import torch

        torch.cuda.empty_cache()


class TooLong(ValueError):
    pass


def call(messages, key, version, budget, prefix=""):
    global _active
    if _active and _active[:2] != (key, version):
        unload()
    tok = _active[2] if _active else tokenizer(key)
    ids = encode(tok, messages) + tok.encode(prefix, add_special_tokens=False)
    if len(ids) + 128 > budget:
        raise TooLong(f"输入 {len(ids)} token，超出预算。请选段或改为下游附件。")
    if not _active:
        path = adapter_path(key, version) if version != "B2" else None
        model, _ = load_base(key)
        if path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, path, local_files_only=True)
        _active = (key, version, tok, model.eval())
    import torch

    with torch.inference_mode():
        x = torch.tensor([ids], device="cuda")
        y = _active[3].generate(
            input_ids=x,
            attention_mask=torch.ones_like(x),
            do_sample=False,
            max_new_tokens=min(2048, budget - len(ids)),
            pad_token_id=tok.eos_token_id,
            **(body.decoding(len(ids)) if messages[0]["content"] == body.SYSTEM else {}),
        )
    return prefix + tok.decode(y[0, len(ids) :], skip_special_tokens=True)


def response_prefix(messages, base):
    """Pin shared global constraints, then let the model write the individual blocks."""
    from ..data.chat import compact

    layout = json.loads(messages[1]["content"])["output"]
    first = layout["blocks"][0]
    header = {k: layout[k] for k in ("status", "questions", "assumptions")}
    header["global"] = base.global_text
    fields = {k: v for k, v in first.items() if k not in ("title", "text")}
    start = compact(header)[:-1] + ',"blocks":['
    if "duration_s" in fields:
        block = next(b for b in base.blocks if b.id == fields["id"])
        fields["title"] = block.title
        fields["text"] = f"{block.duration_s:g} 秒。" + "。".join(base.protected) + "。"
        return start + compact(fields)[:-2]
    first_block = next(b for b in base.blocks if b.id == fields["id"])
    fields["title"] = first_block.title
    fields["text"] = "请仅依据已有材料，"
    return start + compact(fields)[:-2]


def infer(req, version="B1", key="qwen4", budget=4096, backend=None):
    if version not in {"B1", "B2", "M1", "M2"} or key not in MODELS:
        raise ValueError("未知模型版本")
    base = generate(req)
    trace = dict(requested=version, actual="B1", model=key, attempts=[], success=False)
    with LOCK:
        if version == "B1":
            unload()
            return base, trace
        if base.status == "clarify" or req.replacement is not None:
            return base, trace
        try:
            messages = prompt(req, base)
        except ValueError as exc:
            base.status = "draft"
            base.notes.append(str(exc))
            return base, trace
        protocol = None
        if version in ("M1", "M2") and not backend:
            try:
                path = adapter_path(key, version)
                protocol = json.loads((path / "manifest.json").read_text("utf8")).get("protocol")
            except (OSError, ValueError, KeyError):
                unload()
                trace["failure"] = "请检查本地权重与适配器文件"
                base.status = "draft"
                base.notes.insert(0, f"{version} 未成功，使用 B1 可编辑草稿。" + trace["failure"])
                return base, trace
        if protocol == body.PROTOCOL:
            messages = body.messages(messages)
            trace["protocol"] = protocol
            prefix = ""
        else:
            prefix = response_prefix(messages, base)
        trace["prefill"] = prefix
        for attempt in range(2):
            try:
                raw = (
                    backend(messages, key, version, budget)
                    if backend
                    else call(messages, key, version, budget, prefix)
                )
            except TooLong as e:
                if attempt:
                    trace["failure"] = "修复超预算"
                    break
                base.status = "clarify"
                base.questions = [str(e)]
                base.blocks = []
                return base, trace
            except (ImportError, OSError, RuntimeError, ValueError, KeyError) as exc:
                trace["failure"] = (
                    "请使用模型环境并检查本地权重与适配器文件"
                    if isinstance(exc, (OSError, ImportError))
                    else str(exc)[:160] if isinstance(exc, ValueError) else type(exc).__name__
                )
                unload()
                break
            trace["attempts"].append({"raw": raw})
            try:
                out = (
                    body.restore(req, base, raw, allow_wrapper=True)
                    if protocol == body.PROTOCOL
                    else merge(req, base, json.loads(raw))
                )
                trace.update(actual=version, success=True)
                out.notes.append(
                    f"{key} · {version} · " + ("修复后通过" if attempt else "首次通过")
                )
                return out, trace
            except (ValueError, TypeError, KeyError) as exc:
                error = str(exc)[:240]
                trace["attempts"][-1]["error"] = error
                messages = messages + [
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": "只修复以下错误，重新输出完整 JSON。" + error},
                ]
        base.status = "draft"
        base.notes.insert(
            0, f"{version} 未成功，使用 B1 可编辑草稿。" + trace.get("failure", "结构校验失败")
        )
        return base, trace
