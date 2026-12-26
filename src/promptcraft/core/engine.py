import re

from ..generators import templates
from .edit import revise, target_range, transform
from .models import Request, Result, validate
from .rules import extract, resolve


def generate(req: Request) -> Result:
    if req.action == "revise":
        if req.previous:
            return revise(req)
        if not req.old_text.strip():
            return Result(status="clarify", questions=["请粘贴旧稿或选择最近一次结果。"])
        return import_text(req)

    if req.action == "rewrite" and not (req.previous or req.old_text.strip()):
        return Result(status="clarify", questions=["请粘贴需要改写的旧稿或选择最近一次结果。"])
    if req.action == "rewrite" and req.previous and not req.old_text.strip():
        validate(req.previous, req.scene)
        revised = req.previous.model_copy(deep=True)
        if not revised.blocks:
            raise ValueError("旧稿没有可改写的内容")
        for block in revised.blocks:
            block.text = transform(block, req.brief or "精简", None) or block.text
        revised.status = "draft"
        revised.notes.append("沿用了原稿的结构与全局条件。请核对改写要求，未覆盖的内容可手动编辑。")
        validate(revised, req.scene)
        return revised
    if req.action == "rewrite":
        prior = extract(req.scene, req.old_text)
        defaults = {k: vs[0] for k, vs in prior.items() if len(vs) == 1 and k != "page"}
        req = req.model_copy(update={"project": {**req.project, **defaults}})
    if (target_range(req.brief, req.scene) and re.search("只改|换成|修改|改成", req.brief)
            and req.action == "create"):
        return revise(req)
    resolved = resolve(req)
    if isinstance(resolved, Result):
        return resolved
    cfg, sources, assumptions, notes = resolved
    result = Result(status="draft", settings=cfg, sources=sources, assumptions=assumptions, notes=notes)
    topic = req.brief.strip()
    if req.scene == "ppt" and "确认" in sources.values():
        # 选择后的正文只复述生效的数值，原话完整留在请求中。
        for key, pattern in {"pages": r"\d+\s*页", "minutes": r"\d+(?:\.\d+)?\s*分钟",
                             "aspect_ratio": r"\d+[:：]\d+|竖屏|横屏|方屏",
                             "language": "中文|英文"}.items():
            if sources.get(key) == "确认":
                topic = re.sub(pattern, "", topic)
    if req.action == "rewrite":
        prior = req.old_text.strip()
        topic = prior + ("\n改写要求：" + topic if topic else "")
        result.notes.append("已按模板整理旧稿，复杂改写请核对并手动调整。")
    inline = [m.description for m in req.materials if m.mode == "inline_text"]
    for m in req.materials:
        if m.mode == "downstream_attachment":
            result.notes.append(f"下游另附 {m.id} · {m.description}")
    empty = re.sub(r"帮我|请|想要|做个?|拍个?|制作|给我|生成|一个|一份|视频|广告|[Pp][Pp][Tt]|幻灯片|分镜|竖屏|横屏|\d+(?:页|秒|镜)|[\s，。！,.]", "", topic)
    if not empty.strip() and not req.facts and not inline:
        topic = "【填写汇报主题】" if req.scene == "ppt" else "【填写商品名称及外观】"
        result.notes.append("主题待补充，括号内容请自行填写。")
        if not req.skip:
            result.status = "clarify"
            result.questions = ["这次汇报的主题是什么？" if req.scene == "ppt" else "这次想展示什么商品？"]
    else:
        result.status = "draft" if req.action == "rewrite" else "ready"
        if not empty.strip():
            topic = (req.facts or inline)[0]
    if req.scene == "ppt":
        templates.ppt(req, result, topic)
    else:
        templates.video(req, result, topic)
        if req.action == "rewrite":
            # 不把其他镜头的旧稿或个人改写备注拼进任何单镜。
            result.notes.append("请对照旧稿核实商品动作与镜头细节。")
    if inline:
        citation = "提供的材料：" + "；".join(inline)
        if req.scene == "ppt":
            result.global_text += "\n" + citation
        else:
            for block in result.blocks:
                block.text += citation
        result.protected.extend(inline)
    validate(result, req.scene)
    return result


def import_text(req):
    """仅在可识别编号和范围时改动粘贴稿。"""
    from .models import Block, page_id
    ppt = req.scene == "ppt"
    pattern = (r"^第\s*(\d+)(?:[–-](\d+))?\s*页[ ·:：]*(.*)$" if ppt else
               r"^镜头\s*(\d+)\s*·\s*([\d.]+)–([\d.]+) 秒 · (.*)$")
    matches = list(re.finditer(pattern, req.old_text, flags=re.M))
    if not matches:
        return Result(status="clarify", questions=["旧稿缺少可识别的页码或时间轴，请按导出格式粘贴，或切换到整稿改写。"])
    old = Result(status="draft", global_text=req.old_text[:matches[0].start()].strip(),
                 notes=["粘贴稿的事实与限制需手动复核。"])
    for i, m in enumerate(matches):
        stop = matches[i+1].start() if i+1 < len(matches) else len(req.old_text)
        body = req.old_text[m.end():stop].strip()
        if ppt:
            a, b = int(m[1]), int(m[2] or m[1])
            old.blocks.append(Block(id=page_id(a, b), title=m[3] or "内容", pages=(a,b), text=body or m[3]))
        else:
            old.blocks.append(Block(id=f"s{m[1]}", title=m[4], text=body,
                                    duration_s=round(float(m[3])-float(m[2]), 3)))
    if ppt:
        old.settings = {"pages": old.blocks[-1].pages[1]}
        if len(matches) == 1 and old.blocks[0].pages[0] == old.settings["pages"]:
            old.settings["page"] = old.settings["pages"]
    else:
        old.settings = {"shot_count": len(matches), "duration_s": float(matches[-1][3])}
    return revise(req.model_copy(update={"previous": old}))
