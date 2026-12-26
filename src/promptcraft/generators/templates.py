"""B1 确定性模板。资料仅作为文字或下游附件说明。"""
import re

from ..core.models import Block, page_id, millis, seconds


def language(cfg):
    return {"en": "英文", "zh": "中文"}.get(cfg["language"], cfg["language"])


def restrictions(req):
    items = [f"禁止{item}" for item in req.forbidden]
    for m in re.finditer(r"(?:不(?:要|得|可|许|出现|写|露|显示|添加|提|拍|加|含|用)|别|避免|严禁|禁止|勿)[^，。；、,\n！!]*", req.brief):
        items.append(m[0])
    return list(dict.fromkeys(items))


def ppt(req, result, topic):
    c = result.settings
    paper = "论文" in topic or any("论文" in m.description for m in req.materials)
    progress = "进展" in topic
    audience = c.get("audience") or ("导师与课题组" if "组会" in topic else
                                     "答辩评委" if "答辩" in topic else "项目讨论者")
    scope = f"严格 {c['pages']} 页，含封面" if c["pages"] > 1 else "仅制作 1 页"
    if "page" in c:
        scope = f"只设计原稿第 {c['page']} 页"
    timing = f"汇报 {c['minutes']:g} 分钟，优先呈现关键证据。" if c.get("minutes") else ""
    intro = f"为{audience}制作{language(c)} PPT，{scope}。{timing}"
    if paper:
        intro += "请依据随附论文逐项取证，标明章节、图表编号或页码；未报告的指标请留空。"
        if not any(m.mode == "inline_text" and "论文" in m.description for m in req.materials):
            result.notes.append("请在制作工具中附上论文原文。")
    result.protected = req.facts + restrictions(req)
    intro += f"\n任务要求：{topic}"
    if req.facts:
        intro += "\n已知事实：" + "；".join(req.facts)
    if req.forbidden:
        intro += "\n限制：" + "；".join("禁止" + s for s in req.forbidden)
    intro += (f"\n版式采用 {c['aspect_ratio']}，{c['style']}。每页只讲一个观点，图表可编辑，出处放页脚。"
              "区分已有证据与拟议工作，缺证据处标注待核实，不得编造数据、文献或结论。")
    if c.get("notes") or "讲稿" in topic:
        intro += "逐页附简短讲稿。"
    result.global_text = intro

    first = ("封面", "用题目和一句研究问题开场，标明作者与出处。" if paper else "以主题和本次需要讨论的问题开场。")
    motivation = ("目标与背景", "用前后对照图概括问题、现状与本次目标。")
    method = ("方法与过程", "画出输入、关键步骤、输出与验证方式，用箭头标出依赖。")
    evidence = ("证据核查", "用对照表列出关键判断、对应依据和仍然缺失的证据。")
    compare = ("结果对照", "用可编辑表格比较同一条件下的结果，标明指标方向、单位和来源。")
    final = ("结论与下一步", "区分证据支持的结论、未解问题与一项拟议的验证工作。")
    if paper:
        motivation = ("研究动机", "并列展示研究对象、已有方法的不足与论文要解决的问题。")
        method = ("方法拆解", "画训练和推理两条数据流，标明各阶段可见的信息，只画论文实际采用的步骤。")
        compare = ("基线比较", "仅比较相同评估协议下的基线与本文方法，列出实际报告的指标、单位与表号。协议不同则分开展示。")
    if "迁移" in topic:
        motivation = ("迁移动机", "并列画出源域与目标域，对照信号来源、预测目标与迁移动机。")
        method = (method[0], method[1] + "核对预训练、冻结、微调与测试的边界。")
    if progress:
        motivation = ("阶段目标", "用里程碑时间线对照原计划与当前进度，标明偏差。")
        method = ("已完成工作", "仅列出已有记录支持的工作量和交付物，未完成项单列。")
        evidence = ("当前阻碍", "用问题、证据、影响三列呈现阻碍，不把推测当作原因。")
    if "答辩" in topic:
        compare = ("贡献与工作量", "按研究问题、个人工作、贡献与实验证据逐项对照。")
    leakage = bool(re.search("泄露|泄漏", topic))
    if leakage:
        evidence = ("数据泄露核查", "展示数据划分，检查被试是否跨集合、滑窗与划分的先后顺序、归一化统计量来源、"
                    "预训练数据与测试集是否重叠。逐项标明“已说明”或“尚无法判断”，附章节或页码，评估跨被试泛化证据。")
    if c.get("page") or c["pages"] == 1:
        title, body = evidence if leakage else ("核心问题", "用结论式标题和一张主图回答任务中的核心问题，图下给出依据与局限。")
        p = c.get("page", 1)
        result.blocks = [Block(id=f"p{p}", pages=(p, p), title=title, text=body)]
        return

    n = c["pages"]
    extra = [("材料与范围", "用示意图说明样本、材料来源与适用边界，未知项留空。"),
             ("局限与风险", "逐项对照限制与可能影响，区分已观察现象和推测。"),
             ("关键细节", "放大一个影响结果的关键步骤，标注依据。"),
             ("讨论", "列出两项待讨论的问题，说明需要补充的证据。")]
    if n > 10:
        result.global_text += "各页组按所列页码逐页展开，不重复观点。"
        count = 6
    else:
        count = n
    middle = [motivation, method, evidence, compare] + extra
    if count < 6:
        middle = ([evidence, method, compare] if leakage else [compare, method, motivation])
    plan = [first] + middle[:count-2] + [final]
    if n == 2:
        plan[-1] = evidence if leakage else compare
    pos = 1
    for i, (title, body) in enumerate(plan):
        width = 1
        if n > 10 and 0 < i < count-1:
            width = (n-2)//4 + int(i <= (n-2) % 4)
        end = pos + width - 1
        result.blocks.append(Block(id=page_id(pos, end), pages=(pos, end), title=title, text=body))
        pos = end + 1


def product(topic):
    for part in re.split(r"[，,。；\n]", topic):
        part = re.sub(r"\d+(?:\.\d+)?\s*秒|\d+\s*个?镜头?|\d+[:：]\d+|竖屏|横屏|单镜头?|视频|广告", "", part)
        part = re.sub(r"^(?:请|帮我|给|为|拍摄|制作|做|拍|图里|图中|参考图中|一条|一个|一款|个|的|\s)+", "", part)
        part = re.split(r"做|拍|制作|主打|卖点|突出|展示", part)[0].strip(" 的")
        if part:
            return part
    return "指定商品"


def video(req, result, topic):
    c = result.settings
    count, total = c["shot_count"], millis(c["duration_s"])
    ref = (c.get("mode") in ("image", "image_to_video", "i2v") or
           any(m.mode == "downstream_attachment" for m in req.materials)
           or re.search("图中|图里|参考图|图生", topic))
    if ref:
        result.notes.append("每次生成都在下游附同一张商品参考图。")
    subject = product(topic)
    opening = bool(re.search("单手(?:打开杯盖|开盖)", topic)) and not re.search(
        r"(?:不要|禁止|不许|避免|别|不)[^，。；,]*开盖", topic)
    if opening:
        result.notes.append("开盖方式不明确时请补充开盖图或动作说明。")
    if re.search("认证|价格|性能|时长", topic):
        result.notes.append("未提供佐证的性能、价格和认证不写入卖点。")
    ratio = c["aspect_ratio"]
    frame = {"9:16": "竖屏", "16:9": "横屏", "1:1": "方形"}.get(ratio, "")
    environment = topic + "，" + c["style"]
    setting = "浅木色玄关桌旁放帆布通勤包" if "通勤" in topic else "简洁背景"
    match = re.search(r"(?:^|[，,。；\n])([^，,。；\n]{1,16}(?:场景|背景))", topic)
    if match and "通勤" not in match[1]:
        setting = match[1]
    light = re.search(r"(?:^|[，,。；\n])([^，,。；\n]{0,12}(?:侧光|逆光|自然光|灯光|柔光|顶光|暖光|冷光))", environment)
    setting += "，" + (light[1] if light else ("清晨柔和侧光" if "通勤" in topic else "柔和侧光"))
    style = "，".join(s for s in c["style"].split("，") if s and s not in setting)
    if style:
        setting += "，" + style
    static = re.search("固定镜头|固定机位|镜头静止|镜头固定|不要运镜|不移动|不推拉", environment)
    keep = "保持参考图中的外形、比例、颜色与标识位置" if ref else "保持商品外观、比例与标识位置一致"
    limits = restrictions(req)
    limit_text = "；".join(limits)
    if "字幕" not in topic:
        limit_text += ("；" if limit_text else "") + "画面不叠加文字或新增标识"
    facts = "；".join(req.facts)
    result.protected = [v for v in (subject, keep, setting, limit_text, facts, ratio) if v]
    result.global_text = f"{language(c)}广告，{frame} {ratio}，成片 {seconds(total)} 秒，按以下时间轴剪辑。"
    selling = re.search(r"(?:主打|卖点是|突出)([^，。；,\n]+)", topic)
    feature = selling[1] if selling and not re.search("认证|价格|性能|时长|续航|小时", selling[1]) else ""
    if count > 1 and opening and not re.search("不要文案|不要字幕|无字幕", topic):
        result.subtitle = "单手开盖，从容出发" if "通勤" in topic else "单手开盖"
    for i in range(count):
        duration = total // count + int(i < total % count)
        if count == 1 or i == min(1, count-1):
            title = "呈现卖点"
            action = ("只拍手与杯子，一只手握稳杯身，沿真实结构单手打开杯盖，停留展示打开状态。"
                      if opening else f"完整展示{feature or '商品主体的真实细节'}，动作连贯，停留展示。")
            camera = "固定特写"
        elif i == 0:
            title, camera = "建立场景", "近景，沿桌面缓慢推近"
            action = "杯子直立，停在杯盖与杯身交界处。" if opening else "主体静置，突出整体轮廓。"
        else:
            title = "收尾" if i == count-1 else "细节"
            camera = "中近景，小幅横移后停稳" if i == count-1 else "固定近景"
            action = ("保持开盖状态，" if opening else "保持主体姿态，") + (
                "上方留白，定格商品轮廓。" if i == count-1 else "用侧光呈现表面质感。")
        if static:
            camera = "固定机位，" + ("特写" if title == "呈现卖点" else "近景")
        text = (f"{frame} {ratio}，{seconds(duration)} 秒，{language(c)}广告。{camera}，"
                f"{'参考图中的' if ref else ''}{subject}。{setting}。{action}"
                f"{keep}。{facts + '。' if facts else ''}{limit_text}。")
        result.blocks.append(Block(id=f"s{i+1}", title=title, text=text, duration_s=duration/1000))
