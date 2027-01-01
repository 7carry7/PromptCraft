from contextlib import contextmanager
import json
import math
from pathlib import Path

import torch
from peft import get_peft_model_state_dict
from safetensors.torch import load_file
from trl import DPOTrainer

from ..data.pipeline import read, digest
from ..data.body import PROTOCOL
from ..generators.runtime import identity
from .dataset import snapshot


def source(run, key, pairs, *, counterfactual=False):
    log = json.loads((run / "metrics.json").read_text("utf8"))
    dest = run / "adapter"
    info = json.loads((dest / "manifest.json").read_text("utf8"))
    expected = {**identity(key), "version": "M1"}
    if log.get("protocol") == PROTOCOL:
        expected["protocol"] = PROTOCOL
    if (
        log["status"] != "passed"
        or log["stage"] != "sft"
        or log["overfit"]
        or info != expected
        or not log["best"]
        or digest(dest / "adapter_model.safetensors") != log["weights"]
        or digest(Path(log["best"]) / "adapter_model.safetensors") != log["weights"]
        or digest(Path(log["best"]) / "adapter_config.json") != digest(dest / "adapter_config.json")
    ):
        raise ValueError("必须使用同一基座已验证的最佳 M1")
    path = Path(log["snapshot"])
    if snapshot(path, key) != log["data"]:
        raise ValueError("SFT 快照已改变")
    groups = {m["group_id"]: m["split"] for m in read(path / "metadata.jsonl")}
    for m in pairs:
        if groups.get(m["group_id"], m["split"]) != m["split"]:
            raise ValueError("偏好对与 SFT 跨集")
        if (
            m.get("template") != ("counterfactual-v1" if counterfactual else "M1-" + log["weights"])
            or not m["reason"].strip()
            or not {"preference-text", "preference-product"}.intersection(m["tags"])
        ):
            raise ValueError("候选并非来自指定 SFT")
    return dest


class PairTrainer(DPOTrainer):
    def _prepare_dataset(self, dataset, *args, **kwargs):
        # Already encoded by PromptCraft, including the exact assistant terminator.
        return dataset

    @contextmanager
    def null_ref_context(self):
        if self.ref_adapter_name != "reference" or self.ref_model is not None:
            raise ValueError("禁止使用裸基座或外部参考")
        try:
            self.model.set_adapter("reference")
            # set_adapter makes the selected adapter trainable by default.
            for k, v in self.model.named_parameters():
                if ".reference." in k:
                    v.requires_grad_(False)
            yield
        finally:
            self.model.set_adapter("default")


@torch.no_grad()
def probe(trainer, parent, log, original=None):
    model = trainer.model.eval()
    expected = load_file(parent / "adapter_model.safetensors")
    for name in ["reference", "default"] if original is None else ["reference"]:
        state = get_peft_model_state_dict(model, adapter_name=name, save_embedding_layers=False)
        if (
            not expected
            or state.keys() != expected.keys()
            or any(not torch.equal(state[k].cpu(), v) for k, v in expected.items())
        ):
            raise ValueError("参考或初始策略与 M1 不一致")
    batch = trainer._prepare_inputs(trainer.data_collator([trainer.eval_dataset[0]]))
    with trainer.accelerator.autocast():
        ref = torch.stack(trainer.compute_ref_log_probs(batch)).flatten().float().cpu()
    if original is not None:
        torch.testing.assert_close(ref, original, rtol=0, atol=0)
        log["reference_after"] = ref.tolist()
        return
    with trainer.accelerator.autocast():
        pred = trainer.concatenated_forward(model, batch)
    policy = torch.cat([pred["chosen_logps"], pred["rejected_logps"]]).float().cpu()
    torch.testing.assert_close(ref, policy, rtol=0, atol=1e-4)
    loss, chosen, rejected = trainer.dpo_loss(
        policy[:1], policy[1:], ref[:1], ref[1:], loss_type="sigmoid"
    )
    margin = (chosen - rejected).item()
    if abs(margin) > 1e-4 or not math.isclose(loss.item(), math.log(2), abs_tol=1e-4):
        raise ValueError("DPO 初始损失或间隔异常")
    log["initial"] = dict(
        reference=ref.tolist(), policy=policy.tolist(), margin=margin, loss=loss.item()
    )
    return ref
