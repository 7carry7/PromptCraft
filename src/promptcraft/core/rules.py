import re
from pathlib import Path

import yaml

from ..paths import CONFIG, LOCAL
from .models import Result, millis, seconds


def read(path: Path):
    if not path.exists():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ValueError(f"请检查 {path.name} 的 YAML 格式") from exc
    if not isinstance(data, dict):
        raise ValueError(f"请检查 {path.name} 的格式")
    return data


LABELS = {"pages": "页数", "minutes": "分钟", "shot_count": "镜头数", "style": "风格",
          "language": "语言", "aspect_ratio": "画幅", "duration_s": "时长（秒）"}


def extract(scene, text):
    clean = re.sub(r"\s+", "", text).replace("：", ":")
    digits = "零一二三四五六七八九"

    def number(match):
        raw = match[0].replace("两", "二")
        if "十" not in raw:
            return str(digits.index(raw))
        tens, units = raw.split("十")
        return str(10 * digits.index(tens or "一") + digits.index(units or "零"))

    clean = re.sub(r"(?<![第零一二三四五六七八九十])(?:[一二两三四五六七八九]?十[一二三四五六七八九]?|[一二两三四五六七八九])(?=页|个?镜|秒|分钟)",
                   number, clean)
    found = {}

    def add(key, value):
        if value not in found.setdefault(key, []):
            found[key].append(value)

    for ratio in re.findall(r"(?<!\d)([1-9]\d*:[1-9]\d*)(?!\d)", clean):
        add("aspect_ratio", ratio)
    if "aspect_ratio" not in found:
        for word, ratio in [("竖屏", "9:16"), ("横屏", "16:9"), ("方屏", "1:1")]:
            if word in clean:
                add("aspect_ratio", ratio)
    for word, lang in [("中文", "zh"), ("英文", "en")]:
        if word in clean:
            add("language", lang)
    if scene == "ppt":
        for n in re.findall(r"(?<![第到至–~\d.-])(\d+)页", clean):
            add("pages", int(n))
        for n in re.findall(r"(\d+(?:\.\d+)?)分钟", clean):
            add("minutes", float(n))
        if m := re.search(r"第(\d+)页", clean):
            if "pages" not in found or re.search("只做|只要|仅做|单页", clean):
                add("page", int(m[1]))
        if "单页" in clean and "page" not in found:
            add("pages", 1)
    else:
        for n in re.findall(r"(?<![第\d.])(\d+)个?镜(?:头)?", clean):
            add("shot_count", int(n))
        if "单镜" in clean:
            add("shot_count", 1)
        for m in re.finditer(r"(\d+(?:\.\d+)?)秒", clean):
            per = re.search(r"(?:各|每(?:个)?镜(?:头)?|每段)(?:为|是|时长)?$", clean[:m.start()])
            add("each_s" if per else "duration_s", float(m[1]))
    return found


def conflict(q, options, cfg, sources):
    return Result(status="clarify", questions=[q], choices=options,
                  settings=cfg, sources=sources)


def resolve(req):
    cfg, sources = {}, {}
    for layer, origin in [
        (read(CONFIG / "defaults.yaml")[req.scene], "通用"),
        (read(LOCAL / "personal.yaml").get(req.scene, {}), "个人"),
        (req.preferences, "个人"), (read(LOCAL / "project.yaml").get(req.scene, {}), "项目"),
        (req.project, "项目"), (req.constraints, "本次设置")
    ]:
        if not isinstance(layer, dict):
            raise ValueError(f"请检查{origin}预设的字段格式")
        for key, value in layer.items():
            if value is not None and value != "":
                cfg[key], sources[key] = value, origin
    if req.target_profile:
        cfg["target_profile"], sources["target_profile"] = req.target_profile, "本次设置"
    choice = req.choice
    explicit = extract(req.scene, req.brief)
    for key, values in explicit.items():
        if sources.get(key) == "本次设置" and cfg[key] not in values:
            values.append(cfg[key])
    conflicts = [LABELS.get(key, key) for key, values in explicit.items() if len(values) > 1]
    if len(conflicts) > 1:
        return conflict("请统一以下冲突条件再生成：" + "、".join(conflicts),
                        ["修改需求中的数值", "调整本次设置"], cfg, sources)
    for key, values in explicit.items():
        if len(values) > 1:
            if not choice or len(values) > 2:
                return conflict(f"{LABELS.get(key,key)}有多个值，请选择或修改需求。分歧值为 {values}",
                                [f"采用 {v}" for v in values] if len(values) == 2 else [], cfg, sources)
            cfg[key], sources[key] = values[choice-1], "确认"
            choice = None
        else:
            cfg[key], sources[key] = values[0], "原话"

    for key in ("page", "pages", "shot_count"):
        if key in cfg and (type(cfg[key]) is not int or not 1 <= cfg[key] <= 1000):
            raise ValueError("页码、页数与镜头数须为 1 到 1000 的整数")
    if "minutes" in cfg and (type(cfg["minutes"]) not in (int,float) or not 0 < cfg["minutes"] <= 1440):
        raise ValueError("汇报分钟数须大于零且不超过一天")
    for name in ("language", "style", "target_profile", "mode", "audience"):
        if name in cfg and not isinstance(cfg[name], str):
            raise ValueError(f"{name} 应为文本")
    if not re.fullmatch(r"[1-9]\d*:[1-9]\d*", str(cfg["aspect_ratio"])):
        raise ValueError("画幅请填写宽高比，例如 16:9")
    if "page" in cfg and sources["pages"] in ("原话", "本次设置") and cfg["page"] > cfg["pages"]:
        raise ValueError("指定页超过总页数，请修正页码或增加总页数")

    profile = {**read(CONFIG / "platforms.yaml"), **read(LOCAL / "platforms.yaml")}.get(
        cfg["target_profile"], {})
    if not isinstance(profile, dict):
        raise ValueError("请检查目标工具的能力配置")
    notes = []
    if not (profile.get("verified_on") and profile.get("source")):
        notes.append("工具能力未核实，请在下游确认" + "、".join(profile.get("unknown", ["输入限制"])) + "。")
        profile = {}
    elif unknown := profile.get("unknown"):
        notes.append("尚未核实：" + "、".join(unknown))
    if req.scene == "ad_video":
        count = cfg["shot_count"]
        total = millis(cfg["duration_s"])
        if "each_s" in cfg:
            requested = count * millis(cfg["each_s"])
            if sources["duration_s"] in ("通用", "个人", "项目") and sources["each_s"] in ("本次设置", "原话"):
                total = requested
                sources["duration_s"] = "逐镜合计"
            if total != requested:
                if not choice:
                    if req.choice:
                        return conflict("还有逐镜时长冲突，请统一需求和设置中的数值。", [], cfg, sources)
                    avg = seconds(total // count)
                    split = f"每镜 {avg} 秒" if not total % count else "按毫秒均分余量"
                    return conflict("总时长与各镜之和冲突，请选择保留哪一项。", [
                        f"保留 {seconds(total)} 秒，{split}",
                        f"保留各镜时长，共 {seconds(requested)} 秒"], cfg, sources)
                if choice == 2:
                    total = requested
                else:
                    cfg.pop("each_s")
                    sources.pop("each_s", None)
                choice = None
                sources["duration_s"] = "确认"
        if total < count:
            raise ValueError("每镜至少需要 1 毫秒，请增加总时长或减少镜头")
        cfg["duration_s"] = total / 1000
        fixed = sorted(millis(v) for v in profile.get("durations_s", []))
        if fixed and (total % count or total // count not in fixed):
            if not choice:
                if req.choice:
                    return conflict("单镜时长仍不符合已核实的平台限制，请调整目标工具或片段长度。", [], cfg, sources)
                return conflict("单镜目标不符合已核实的工具时长，请选择处理方式。",
                                ["保留目标，分段生成后裁剪", "保留目标，改用通用工具"], cfg, sources)
            if choice == 1:
                notes.append(f"按工具可用片段时长 {list(map(seconds, fixed))} 秒分段生成，后期裁剪到时间轴。")
            else:
                cfg["target_profile"], sources["target_profile"] = "generic_video_zh", "确认"
                notes.append("已改用通用方案，时长限制未核实。")
    assumptions = []
    for k, v in cfg.items():
        if k in LABELS and sources[k] in ("通用", "个人", "项目"):
            if k == "pages" and "page" in cfg:
                continue
            if k == "language":
                v = {"zh": "中文", "en": "英文"}.get(v, v)
            assumptions.append(f"{LABELS[k]} {v}（{sources[k]}）")
    return cfg, sources, assumptions, notes
