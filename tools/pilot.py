"""生成首次人工复核队列。不授予训练许可。"""

from promptcraft.core.models import Request
from promptcraft.core.engine import generate
from promptcraft.data.pipeline import Sample, write
from promptcraft.paths import LOCAL

items = [
    ("ppt", "组会解读一篇关于海洋声学的论文，5页，原文另附，不得推测准确率", "论文 缺资料 负面约束"),
    ("ppt", "两种图像压缩算法实验对比，只做第 5 页，注明单位", "实验对比 单页"),
    ("ppt", "气象站布设进展，4页", "进展 短口语"),
    ("ppt", "毕业答辩展示古籍修复流程，6页", "答辩"),
    ("ppt", "社区图书馆无障碍改造项目，3页", "项目"),
    ("ad_video", "白瓷花瓶，静物，米色背景，固定机位，单镜头", "静物 短口语"),
    ("ad_video", "橙色拉链包，主打单手拉开拉链，2镜，不露脸", "动作 负面约束"),
    ("ad_video", "露营灯，户外场景，禁止新增文字", "场景 错文案"),
    ("ad_video", "圆形木钟，参考图，禁止表盘变形", "变形 参考图"),
    ("ad_video", "蓝色收纳盒，不要写价格，9秒3镜", "缺资料 负面约束"),
]
rows = []
for i, (scene, text, tags) in enumerate(items):
    req = Request(scene=scene, brief=text)
    target = generate(req)
    name = f"pilot-{i+1:02}"
    print(name, target.status, len(target.blocks), target.blocks[0].text)
    rows.append(
        Sample(
            id=name,
            group_id=name,
            source="synthetic",
            split="train",
            request=req,
            target=target,
            tags=tags.split(),
            reason="模板候选，需核对事实与可执行性",
        ).model_dump(mode="json", by_alias=True)
    )
write(LOCAL / "pilot.jsonl", rows)
