import re

from .models import Block, Result, label, page_id, validate
from .rules import extract


def target_range(text, scene):
    unit = "页" if scene == "ppt" else "镜"
    match = re.search(r"第\s*([一二两三四五六七八九十]|\d+)\s*(?:[页镜]?\s*[-至到–~]\s*第?\s*(\d+))?\s*个?\s*" + unit, text)
    if not match:
        return None
    a = int(match[1]) if match[1].isdigit() else "零一二三四五六七八九十".index(match[1].replace("两", "二"))
    return a, int(match[2] or a)


def transform(block, instruction, replacement):
    text = block.text
    if replacement is not None:
        return replacement.strip()
    if "表格" in instruction:
        return "用可编辑表格呈现，按检查项、证据、判断分列。" + text
    if "图表" in instruction:
        return "突出主图，用标注指明关键差异，附数据来源。" + text
    if "简洁" in instruction or "精简" in instruction:
        if block.pages:
            compact = text.split("。")[0] + "。"
            if compact == text:
                compact = re.sub("用题目和一句研究问题开场|以主题和本次需要讨论的问题开场",
                                 "点明主题", text)
                compact = re.sub("仅列出|逐项|一张|关键|主要|已有记录支持的", "", compact)
            return compact
        return (text.replace("，动作连贯，停留展示", "").replace("，停留展示打开状态", "")
                .replace("，定格商品轮廓", "").replace("，突出整体轮廓", "")
                .replace("，停在杯盖与杯身交界处", "").replace("完整展示", "展示"))
    if re.search("减少.*运动|固定|别动|静止", instruction):
        return re.sub(r"近景，沿桌面缓慢推近|中近景，小幅横移后停稳|固定特写|固定近景",
                      "固定机位，保持构图稳定", text)
    if "亮" in instruction:
        return "适当提亮主体，保留高光细节。" + text
    return None


def revise(req):
    old = req.previous
    if not old or not old.blocks:
        return Result(status="clarify", questions=["请粘贴旧稿或选择最近一次结果。"])
    validate(old, req.scene)
    if req.facts or req.forbidden or req.materials or req.constraints or any(
            k != "page" and any(v != old.settings.get(k) for v in vals)
            for k, vals in extract(req.scene, req.brief).items()):
        return Result(status="clarify", questions=["会影响全局约束或时间轴，请在原需求中修改后重新生成。"])
    span = target_range(req.brief, req.scene)
    ids = set(req.edit_ids)
    if span and req.scene == "ad_video":
        if not 1 <= span[0] <= span[1] <= len(old.blocks):
            raise ValueError("镜头编号超出原稿")
        ids = {f"s{i}" for i in range(span[0], span[1]+1)}
        span = None
    if req.scene == "ppt" and span:
        a, b = span
        if a > b or a < old.blocks[0].pages[0] or b > old.blocks[-1].pages[1]:
            raise ValueError("修改页码超出原稿")
        ids = {x.id for x in old.blocks if x.pages[0] <= b and x.pages[1] >= a}
    if not ids:
        return Result(status="clarify", questions=["请选择需要修改的页面或镜头。"])
    originals = {x.id: x for x in old.blocks}
    if not ids <= originals.keys():
        raise ValueError("修改编号不在原稿中")
    selected = [x for x in old.blocks if x.id in ids]
    splits = span and any(x.pages[0] < a or x.pages[1] > b for x in selected)
    if (splits or len(ids) > 1) and not req.confirmed_scope:
        names = "、".join(map(label, selected))
        action = f"拆分后只改第 {a}–{b} 页" if splits else "修改所选范围"
        return Result(status="clarify", questions=[f"涉及 {names}，确认{action}？"],
                      choices=["确认修改", "取消"])
    if req.replacement is not None and len(ids) != 1:
        raise ValueError("手动替换一次只支持一块")
    result = old.model_copy(deep=True)
    result.blocks = []
    for x in old.blocks:
        if x.id not in ids:
            result.blocks.append(x)
            continue
        # 仅把目标块交给模板，未选内容永远从原稿合并。
        text = transform(x, req.brief, req.replacement)
        if text is None:
            result.status = "draft"
            result.notes.append("模板无法可靠执行这项改写，已保留原文，请在所选块中手动编辑。")
            result.blocks = old.blocks
            return result
        if x.duration_s and req.replacement is not None:
            times = re.findall(r"(\d+(?:\.\d+)?)\s*秒", text)
            original = re.findall(r"(\d+(?:\.\d+)?)\s*秒", x.text)
            if times != original:
                raise ValueError("局部编辑不能改动秒数，请在原需求调整时间轴")
        if span:
            lo, hi = x.pages
            ranges = [(lo, min(a-1, hi), x.text), (max(lo, a), min(hi, b), text),
                      (max(lo, b+1), hi, x.text)]
            for start, end, body in ranges:
                if start <= end:
                    result.blocks.append(Block(id=page_id(start, end), pages=(start, end),
                                               title=x.title, text=body))
        else:
            result.blocks.append(Block(**{**x.model_dump(), "text": text}))
    merged = {x.id: x for x in result.blocks}
    if any(merged.get(k) != originals[k] for k in originals.keys() - ids):
        raise ValueError("修改超出所选范围")
    validate(result, req.scene)
    return result
