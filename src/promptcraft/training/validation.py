import json
from pathlib import Path
import torch
from peft import PeftModel
from ..core.models import Request, Result, render
from ..core.engine import generate
from ..data.chat import encode, prompt, merge
from ..data import body
from ..data.pipeline import read, write, digest
from ..generators.runtime import identity, load_base, tokenizer, response_prefix
from ..evaluation.suite import blind
from .bench import dump
from .dataset import snapshot


@torch.inference_mode()
def decode(model, tok, ids, limit):
    if limit <= 0:
        raise ValueError("生成预算不足")
    x = torch.tensor([ids], device=model.device)
    y = model.generate(
        input_ids=x,
        attention_mask=torch.ones_like(x),
        use_cache=True,
        max_new_tokens=min(limit, 2048),
        do_sample=False,
        pad_token_id=tok.eos_token_id,
    )[0, len(ids) :].tolist()
    return y


def inputs(tok, req, protocol=None):
    base = generate(req)
    messages = prompt(req, base)
    if protocol == body.PROTOCOL:
        return base, "", encode(tok, body.messages(messages))
    prefix = response_prefix(messages, base)
    return base, prefix, encode(tok, messages) + tok.encode(prefix, add_special_tokens=False)


def output(model, tok, case, budget, version, protocol=None):
    req = Request.model_validate(case["request"])
    base, prefix, ids = inputs(tok, req, protocol)
    y = decode(model, tok, ids, budget - len(ids))
    raw = prefix + tok.decode(y, skip_special_tokens=True)
    try:
        text = render(
            body.restore(req, base, raw)
            if protocol == body.PROTOCOL
            else merge(req, base, json.loads(raw))
        )
        error = ""
    except (ValueError, TypeError, KeyError) as e:
        text, error = raw, str(e)
    return dict(
        id=case["id"],
        request=case["request"],
        version=version,
        text=text,
        error=error,
        tokens=len(y),
        ids=ids,
        generated=y,
    )


@torch.inference_mode()
def decode_group(model, tok, prompts, budget):
    width = max(map(len, prompts))
    x = torch.tensor(
        [[tok.pad_token_id] * (width - len(p)) + p for p in prompts], device=model.device
    )
    y = model.generate(
        input_ids=x,
        attention_mask=x.ne(tok.pad_token_id),
        use_cache=True,
        max_new_tokens=budget - width,
        do_sample=False,
        pad_token_id=tok.pad_token_id,
    )
    return y[:, width:].tolist()


def compare(model, tok, cases, valid, out, log):
    model.eval()
    budget = log["data"]["budget"]
    if log["overfit"]:
        prompts = [x["input_ids"][: x["completion_mask"].index(1)] for x in valid]
        outputs = decode_group(model, tok, prompts, budget)
        probes = [dict(ids=prompts, generated=outputs)]
        dump(out / "formats.json", tok.batch_decode(outputs, skip_special_tokens=True))
        for y in outputs:
            answer = json.loads(tok.decode(y, skip_special_tokens=True))
            Result.model_validate(answer)
        log["formats"] = len(outputs)
    else:

        def run(version):
            rows = [output(model, tok, m, budget, version, log.get("protocol")) for m in cases]
            write(out / (version + ".jsonl"), rows)
            log[version] = dict(
                errors=[r["id"] for r in rows if r["error"]],
                mean_tokens=sum(r["tokens"] for r in rows) / len(rows),
            )
            return rows

        if log["stage"] == "sft":
            with model.disable_adapter():
                run("B2")
            left, right = "B2", "M1"
        else:
            model.set_adapter("reference")
            model.requires_grad_(False)
            run("M1")
            model.set_adapter("default")
            left, right = "M1", "M2"
        probes = run(right)
        log["length_drift"] = log[right]["mean_tokens"] - log[left]["mean_tokens"]
        blind(out / (left + ".jsonl"), out / (right + ".jsonl"), out / "blind")
    write(out / "probes.jsonl", (dict(ids=p["ids"], generated=p["generated"]) for p in probes))
    model.load_adapter(out / "adapter", "restored", local_files_only=True)
    model.set_adapter("restored")
    verify_outputs(model.eval(), tok, out, budget)
    log["reload"] = True


def verify_outputs(model, tok, out, budget):
    rows = read(out / "probes.jsonl")
    if not rows:
        raise ValueError("缺少重载探针")
    for row in rows:
        ids = row["ids"]
        actual = (
            decode_group(model, tok, ids, budget)
            if isinstance(ids[0], list)
            else decode(model, tok, ids, budget - len(ids))
        )
        if actual != row["generated"]:
            raise ValueError("重载生成不一致")
    print("一致", len(rows))


def verify_run(path):
    log = json.loads((path / "metrics.json").read_text("utf8"))
    manifest = json.loads((path / "adapter/manifest.json").read_text("utf8"))
    version = "M1" if log["stage"] == "sft" else "M2"
    expected = {**identity(log["base"]), "version": version}
    if log.get("protocol") == body.PROTOCOL:
        expected["protocol"] = body.PROTOCOL
    if log["status"] != "passed" or manifest != expected:
        raise ValueError("实验未通过或适配器清单不符")
    if version == "M2":
        from .preference_trainer import source

        parent = source(Path(log["sft"]), log["base"], [])
        if digest(parent / "adapter_model.safetensors") != log["parent"]:
            raise ValueError("参考来源已变化")
    if (
        snapshot(Path(log["snapshot"]), log["base"]) != log["data"]
        or digest(path / "adapter/adapter_model.safetensors") != log["weights"]
    ):
        raise ValueError("快照或权重变化")
    base, _ = load_base(log["base"])
    model = PeftModel.from_pretrained(base, path / "adapter", local_files_only=True)
    verify_outputs(model.eval(), tokenizer(log["base"]), path, log["data"]["budget"])
