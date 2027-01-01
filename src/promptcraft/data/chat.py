import json
import re
from ..core.models import Result, validate

SYSTEM = """只输出 output 内的 JSON，原样保留结构与数字，只填中文字符串。
global 写成一段制作要求，PPT 必须写明页数和汇报时间（如有）。title 简短，text 写可执行的制作指令。
protected 逐字照抄（包括标点），PPT 放入 global，视频放入每镜 text。禁止编造事实。"""


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def selected(req, base):
    if req.action != "revise" or not req.previous:
        return base.blocks
    from ..core.edit import target_range

    span = target_range(req.brief, req.scene)
    if span:

        def inside(b):
            a, z = b.pages or (int(b.id[1:]),) * 2
            return span[0] <= a <= z <= span[1]

        return [b for b in base.blocks if inside(b)]
    return [b for b in base.blocks if b.id in req.edit_ids]


def prompt(req, base):
    data = req.model_dump(
        mode="json", exclude={"previous", "project", "preferences"}, exclude_defaults=True
    )
    blocks = selected(req, base)
    if not blocks:
        raise ValueError("需先拆分并确认编辑范围")
    data.update(
        settings=base.settings,
        protected=base.protected,
        output={"status":"ready","questions":[],"assumptions":[],"global":"","blocks":[
            {**b.model_dump(exclude={"title","text","schema_version"},exclude_none=True),
             "title":"","text":""} for b in blocks
        ],"notes":[]},
    )
    if req.previous:
        ids = {b.id for b in blocks}
        old = req.previous.blocks
        data["global"] = req.previous.global_text
        data["previous"] = [
            b.model_dump()
            for b in old
            if req.action == "rewrite"
            or b.id in ids
            or (b.pages and any(t.pages[0] <= b.pages[1] and t.pages[1] >= b.pages[0] for t in blocks))
        ]
        data["adjacent"] = [
            b.title
            for i, b in enumerate(old)
            if b.id not in ids and any(x.id in ids for x in old[max(0, i - 1) : i + 2])
        ]
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": compact(data)}]


def completion(req, base, result):
    ids = {b.id for b in selected(req, base)}
    body = result.model_dump(
        by_alias=True, include={"status", "questions", "assumptions", "global_text", "blocks", "notes"}
    )
    body["blocks"] = [
        b.model_dump(exclude={"schema_version"}, exclude_none=True) for b in result.blocks if b.id in ids
    ]
    return [{"role": "assistant", "content": compact(body)}]


_LAYOUT = re.compile(
    r"(?:图表|插图|图片|照片|表格|标题|正文|留白)(?:区域|区)?"
    r"(?:占(?:据)?(?:页面|版面|幻灯片)(?:宽度|高度|面积)?(?:的)?|"
    r"(?:置于|放在|位于)(?:页面)?(?:左侧|右侧|上方|下方|中央)[，,]占比)"
    r"(?:约|为)?\s*$"
)


def layout_ratio(text, match):
    """Only PPT geometry with a named layout element, never a bare percentage."""
    value = match.group().rstrip("%％").strip()
    return (
        match.group().endswith(("%", "％"))
        and bool(_LAYOUT.search(text[:match.start()]))
        and bool(re.fullmatch(r"\d+(?:\.\d+)?", value))
        and 0 < float(value) <= 100
    )


def merge(req, base, data, *, allow_layout=True):
    if (
        not isinstance(data, dict)
        or not {"status", "global", "blocks", "questions", "assumptions", "notes"} <= data.keys()
    ):
        raise ValueError("缺少输出字段")
    answer = Result.model_validate(data)
    want = selected(req, base)

    def layout(bs):
        return [(x.id, x.pages, x.duration_s) for x in bs]

    if answer.status != "ready" or layout(answer.blocks) != layout(want):
        raise ValueError("status 或 blocks 的编号、页码、秒数不符")
    # Catch unsupported measurable claims. This is not a semantic fact checker.
    source = req.model_dump_json(exclude={"preferences", "project"})
    claims = re.compile(
        r"(?:[np]\s*[<>=≤≥]\s*\d+(?:\.\d+)?|(?:19|20)\d{2}年?|"
        r"(?:文献|引用)?\[\d+\]|\d+(?:\.\d+)?\s*(?:%|％|小时|元|例|人次|万元|毫克|mmHg)|"
        r"(?:通过|获得)(?:ISO|CE|FDA|国家)[^，。\n]{0,12}认证)", re.I)
    for b in answer.blocks:
        text = b.title + "\n" + b.text
        for match in claims.finditer(text):
            claim = match.group()
            if allow_layout and req.scene == "ppt" and layout_ratio(text, match):
                continue
            if claim not in source:
                raise ValueError(f"{b.id} 有无来源数据或引用 {claim}，请仅写取证要求，缺失处标待核实")
    out = base.model_copy(deep=True)
    replacements = {b.id: b for b in answer.blocks}
    out.blocks = [replacements.get(b.id, b) for b in base.blocks]
    if req.action != "revise":
        out.global_text = answer.global_text
        if req.scene == "ppt" and not out.global_text.strip():
            raise ValueError("缺少全局制作要求")
    if req.scene == "ppt" and req.action != "revise":
        cfg = base.settings
        for name, unit in (("page" if "page" in cfg else "pages", "页"), ("minutes", "分钟")):
            if name in cfg and not re.search(
                r"(?<![\d.])" + re.escape(f"{cfg[name]:g}") + r"\s*" + unit, out.global_text
            ):
                raise ValueError("全局指令缺少指定" + unit)
    out.notes.extend(answer.notes)
    out.status = "ready"
    validate(out, req.scene)
    return out


def encode(tokenizer, messages, answer=None):
    def chat(seq, generate):
        return tokenizer.apply_chat_template(
            seq, tokenize=True, add_generation_prompt=generate, enable_thinking=False
        )

    prefix = chat(messages, True)
    if answer is None:
        return prefix
    ids = chat(messages + answer, False)
    if ids[: len(prefix)] != prefix or len(ids) <= len(prefix) or not answer[0]["content"].strip():
        raise ValueError("模板前缀不匹配或零监督")
    return ids, [-100] * len(prefix) + ids[len(prefix) :]
