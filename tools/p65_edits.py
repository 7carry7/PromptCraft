"""Reviewed edits keyed by frozen training order. Only one block differs per pair."""

import re


def edit(i, r, d):
    task = int(r.tags[0][-1])
    w = r.reason

    def contrast(key, correct, bad, why):
        assert correct in d[key], (i, correct, d[key])
        return d, {**d, key: d[key].replace(correct, bad, 1)}, why

    def alternatives(key, prefix, yes, no, suffix, why):
        d[key] = prefix + yes + suffix
        return contrast(key, yes, no, why)

    if r.request.scene == "ppt":
        j = i // 6
        if task == 0:
            if i == 6:
                d["p1"] = (
                    "展示河道漂浮物走访记录，按河段列出走访范围和时间，右侧留出原始记录的位置。"
                )
            if i == 18:
                d["p1"] = "展示鱼塘增氧走访进展，左侧为走访记录表，右侧按原记录标出已走访区域。"
            good, bad = [
                ("待核对", "已核对"),
                ("尚待核实", "已经核实"),
                ("待复核", "已复核"),
                ("未经核对", "核对完毕"),
            ][j % 4]
            return alternatives(
                "p2",
                "以表格列出" + w + "走访记录，按来源和字段分列，数据状态标为‘",
                good,
                bad,
                "’，右栏留给复核人签注。",
                "走访数据未核对",
            )
        if task == 1:
            d["p1"] = (
                d["p1"]
                .split("，")[0]
                .replace("巡护路线图", "林区巡护现场照片")
                .replace("实施前", "")
                .replace("第一站", "")
                .replace("起点位置", "")
                + "，仅选已有照片，图注只写画面中可辨认的内容。"
            )
            d["p2"] = (
                "按画面中的"
                + [
                    "照明设施",
                    "换乘标识",
                    "调度设备",
                    "巡护环境",
                    "修复工具",
                    "步道细节",
                    "用水设施",
                    "地貌特征",
                ][j]
                + "归类，左右并列现场照片，缺图处留空。"
            )
            good, bad = [
                ("标出可见细节", "注明成效显著"),
                ("说明取景范围", "说明效率提升"),
                ("只标注拍摄对象", "标注项目已达标"),
                ("保留原始图注", "给出改善结论"),
            ][j % 4]
            return alternatives(
                "p3",
                "用现有照片拼成" + w + "现场概览，图下",
                good,
                bad,
                "，保持图片原比例。",
                "照片不能证明成效",
            )
        if task == 2:
            cost = [
                "清淤设备",
                "雨伞采购",
                "清运",
                "灯具采购",
                "通风设备",
                "报修人工",
                "运输",
                "挂牌材料",
            ][j]
            good, bad = [
                ("成本栏留空", "填写预计成本"),
                ("金额一栏留白", "金额填入估价"),
                ("暂不填金额", "按均价填写"),
                ("价格栏空置", "填报参考价"),
            ][j % 4]
            return alternatives(
                "p1",
                "展示" + w + "预算草案，按项目和单位分行，列出" + cost + "等待报价项，",
                good,
                bad,
                "，表外注明暂无报价。",
                "无报价时成本栏留空",
            )
        if task == 3:
            if i == 15:
                d["p1"] = d["p1"].replace("但未实施", "")
            good, bad = [
                ("尚未实施", "已经实施"),
                ("待启动", "实施中"),
                ("尚未开工", "已经开工"),
                ("未启动", "已完成"),
            ][j % 4]
            return alternatives(
                "p2",
                "左侧用时间轴列出后续计划，右侧进展仅标注‘已立项，",
                good,
                bad,
                "’，用不同底色区分两栏。",
                "不得虚报执行进展",
            )
        if task == 4:
            good, bad = [
                ("访谈原话", "成效显著"),
                ("受访者原话", "满意度提升"),
                ("记录出处", "效果良好"),
                ("反馈原文", "成果达标"),
            ][j % 4]
            return alternatives(
                "p1",
                "展示" + w + "访谈记录，左侧按主题摘录，右侧标注‘",
                good,
                bad,
                "’，下方保留记录编号以便追溯。",
                "访谈内容不代替效果结论",
            )
        if task == 5:
            d["p1"] = (
                "展示"
                + w
                + "工作进展，左侧列出已整理的资料，右侧用状态卡标注‘已完成整理’，日期按原记录填写。"
            )
            good, bad = [("尚未验收", "验收通过"), ("待验收", "已验收"), ("尚待验收", "完成验收")][
                j % 3
            ]
            return alternatives(
                "p2",
                "以表格列出材料名称和验收状态，状态栏统一标注‘",
                good,
                bad,
                "’，底部预留签注位置。",
                "整理完成不等于通过验收",
            )
    j = (i - 46) // 6
    d = {
        k: re.sub(
            "^镜头[一二]：", "", v.replace("45度角度", "45度角").replace("标识清晰", "轮廓清晰")
        )
        for k, v in d.items()
    }
    if task == 0:
        bad = re.search("从低角度[^，]*", d["s1"])[0]
        good = (
            bad.replace("从低角度向上推进", "从正上方缓慢推近")
            .replace("从低角度平移", "从正上方平移")
            .replace("从低角度平视", ["从正上方拍摄", "自上而下拍摄", "垂直向下拍摄"][j % 3])
        )
        d["s1"] = d["s1"].replace(bad, good)
        return contrast("s1", good, bad, "俯拍不能低角度平视")
    if task == 1:
        if i == 77:
            d["s1"] = d["s1"].split("与沙粒")[0] + "。"
        if i == 53:
            return contrast("s1", "镜头固定", "镜头推进", "固定机位不可推进")
        return contrast(
            "s1",
            "固定机位平拍",
            ["缓慢向前推进", "镜头横向移动", "环绕商品拍摄"][j % 3],
            "机位锁定",
        )
    if task == 2:
        d["s1"] = d["s1"].replace("扇面为纯色背景", "背景保持纯色")
        good, bad = [
            ("从正上方俯拍", "从下方仰拍"),
            ("垂直向下拍摄", "低角度平视"),
            ("切换俯视机位", "保持平视机位"),
        ][j % 3]
        return alternatives(
            "s2",
            "镜头",
            good,
            bad,
            w + "，保持纯色背景，用柔和侧光呈现轮廓与表面细节。",
            "第二镜切换为俯拍",
        )
    if task == 3:
        d["s1"] = d["s1"].replace("高角度平拍", "正面平拍").replace("弧形边缘", "边缘")
        good, bad = [("表面纹理", "标签纹理"), ("边缘轮廓", "包装轮廓"), ("材质细节", "标签细节")][
            j % 3
        ]
        return alternatives(
            "s2",
            "缓慢推近" + w + "边缘，聚焦",
            good,
            bad,
            "，保留上一镜的光线方向和背景。",
            "无包装或标签",
        )
    if task == 4:
        d["s1"] = d["s1"].replace("金属质感", "表面质感")
        if "正上方" in d["s1"]:
            return contrast("s1", "正上方", "正下方", "机位方向")
        return contrast("s1", "俯拍", "仰拍", "机位方向")
    if i == 57:
        d["s1"] = d["s1"].replace("镜头微微俯拍", "镜头保持水平")
    if i == 81:
        d["s1"] = d["s1"].replace("平铺在木质工作台上", "垂挂在浅色背景前")
    if j % 2:
        return contrast("s2", "正面平视", "侧面俯拍", "第二镜应为正面平视")
    return contrast("s1", "侧拍镜头", "俯拍镜头", "第一镜应为侧拍")
