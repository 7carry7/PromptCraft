"""重放 10 条独立合成样例的首次逐条修订。仅用于本地工程验证。"""

from promptcraft.data.pipeline import Sample, read, write, digest
from promptcraft.paths import LOCAL

if digest(LOCAL / "pilot.jsonl") != "71b1c6f170f179fc49646f6e51397f3cbe24ffc36da6b74bb35606b2cebdef14":
    raise ValueError("仅限已复核的合成试标文件，内容已变化")
rows = [Sample.model_validate(x) for x in read(LOCAL / "pilot.jsonl")]


def replace(index, page, title, text):
    block = rows[index - 1].target.blocks[page - 1]
    block.title, block.text = title, text


replace(1, 2, "研究问题", "用示意图解释海洋声学研究对象与待验证的问题，不假定使用机器学习方法。")
replace(1, 3, "方法与证据", "按论文原文绘制观测、处理和分析路径，逐步标注方法出处。")
replace(1, 4, "主要发现", "摘录原图表并核对测量条件与单位。未报告准确率时不作估算。")
replace(
    2,
    1,
    "压缩效果",
    "固定测试图集与质量设置，用双列对照表列出两种算法的文件大小、耗时及对应单位。仅列有来源的数据，说明可比条件。",
)
replace(3, 2, "布设进度", "以站点清单绘制位置图，标明计划、施工和已验收三种状态。没有验收记录时留空。")
replace(3, 3, "待处理事项", "按站点列出当前阻碍与待核查资料，不猜测延期原因。")
replace(
    4, 3, "修复过程", "按修复记录绘制操作顺序和各环节检查点，配对同一处书页的前后照片，照片缺失则留空。"
)
replace(5, 2, "通行路线", "以入口到阅览区的路径图标出已记录的障碍点和拟议改造位置，使用不同图例。")
for i, action in [
    (6, "固定画面，用柔和明暗过渡表现瓶口曲线和瓷面质感。"),
    (8, "固定拍摄灯体边缘与周围环境的明暗交界，不叠加性能数据。"),
    (9, "保持正对表盘，固定拍摄木纹和圆形轮廓，不改变刻度或增加文字。"),
    (10, "特写盒身边缘，光线平稳，保持外轮廓完整。"),
]:
    block = rows[i - 1].target.blocks[0 if i == 6 else 1]
    block.text = block.text.replace("完整展示商品主体的真实细节，动作连贯，停留展示。", action)
reasons = [
    "重排动机与结果，去除训练假设",
    "落实同图集比较与单位",
    "改用站点状态和验收记录",
    "补修复记录与同处照片",
    "区别现状与拟议改造",
    "消除静物动作矛盾",
    "两镜均保持包体特征与不露脸，保留原稿",
    "替换空泛卖点，保留文字限制",
    "正对表盘防变形",
    "细化边缘特写，逐镜保留禁价",
]
for row, reason in zip(rows, reasons, strict=True):
    assert row.source == "synthetic" and row.id.startswith("pilot-")
    row.reason = reason
    row.reviewed = row.authorized = row.redacted = True
write(LOCAL / "reviewed.jsonl", (s.model_dump(mode="json", by_alias=True) for s in rows))
