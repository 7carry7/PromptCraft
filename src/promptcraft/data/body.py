"""Versioned body-only protocol. No assistant prefill or target-derived context."""

import json
import re

from .chat import compact, merge, selected

PROTOCOL = "body-v1"


def decoding(width):
    """Block repeated 8-token spans only in new text, not in the request."""
    from transformers import NoRepeatNGramLogitsProcessor

    prevent = NoRepeatNGramLogitsProcessor(8)

    def continuation(input_ids, scores):
        return prevent(input_ids[:, width:], scores)

    return {"logits_processor": [continuation]}


SYSTEM = """只输出一个 JSON 对象，键严格按 output 中的编号和顺序，值为非空中文制作指令字符串，每块一至两句。
PPT 说明本页展示什么、如何排版或取证。广告写具体构图、机位或动作，逐镜衔接。
程序会另加全局要求、编号、时长和 protected，不要复述这些固定字段。禁止虚构事实、数据、日期和引用。"""


def messages(original):
    data = json.loads(original[1]["content"])
    blocks = data.pop("output")["blocks"]
    data["output"] = {b["id"]: "" for b in blocks}
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": compact(data)}]


def fixed(block, protected):
    if "duration_s" in block:
        return f'{block["duration_s"]:g} 秒。' + "。".join(protected) + "。"
    return "请仅依据已有材料，"


def project(row):
    original = row["prompt"]
    data = json.loads(original[1]["content"])
    result = {"prompt": messages(original)}
    expected = [b["id"] for b in data["output"]["blocks"]]
    for side in row.keys() - {"prompt"}:
        answer = row[side]
        if len(answer) != 1 or answer[0]["role"] != "assistant":
            raise ValueError("正文协议要求单条回答")
        blocks = json.loads(answer[0]["content"])["blocks"]
        if [b["id"] for b in blocks] != expected:
            raise ValueError("正文目标编号不匹配")
        body = {}
        for b in blocks:
            text = b["text"].removeprefix(fixed(b, data["protected"])).strip()
            if not text:
                raise ValueError("目标仅含固定约束")
            body[b["id"]] = text
        result[side] = [{"role": "assistant", "content": compact(body)}]
    return result


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("正文编号重复")
    return dict(pairs)


def restore(req, base, raw, *, allow_wrapper=False, allow_layout=True):
    values = json.loads(raw, object_pairs_hook=unique)
    if allow_wrapper and isinstance(values, dict) and list(values) == ["output"]:
        values = values["output"]
    blocks = selected(req, base)
    if not isinstance(values, dict) or list(values) != [b.id for b in blocks]:
        raise ValueError("正文编号与编辑范围不符")
    layout = []
    for b in blocks:
        item = b.model_dump(exclude={"schema_version"}, exclude_none=True)
        text = values[b.id]
        if not isinstance(text, str):
            raise ValueError("正文必须是字符串")
        prefix = fixed(item, base.protected)
        text = text.strip().removeprefix(prefix).strip()
        novel = text
        for phrase in base.protected:
            novel = novel.replace(phrase, "")
        if b.duration_s:
            novel = novel.replace(f"{b.duration_s:g} 秒", "")
        if not re.search(r"\w", novel) or re.search(r"(.{5,}?)\1{2,}", text):
            raise ValueError("缺少有效正文或出现循环重复")
        item["text"] = prefix + text if b.duration_s else text
        layout.append(item)
    return merge(
        req,
        base,
        {
            "status": "ready",
            "questions": [],
            "assumptions": [],
            "global": base.global_text,
            "blocks": layout,
            "notes": [],
        },
        allow_layout=allow_layout,
    )
