"""Additional synthetic validation only. Keep the original pilot assignments."""

from promptcraft.paths import LOCAL, offline
from promptcraft.data.pipeline import Sample, read, export, write, digest
from promptcraft.core.models import Request
from promptcraft.core.engine import generate
from promptcraft.generators.runtime import tokenizer, identity

offline()
if (
    digest(LOCAL / "reviewed.jsonl")
    != "a0e2917ad1602330afa4b825b4836920ffbdc9d60582b8d7d6e9ed4cc06fb23e"
):
    raise ValueError("仅供十条已复核合成试标使用")
rows = [Sample.model_validate(r) for r in read(LOCAL / "reviewed.jsonl")]
for scene, brief in [
    ("ppt", "城市雨水花园项目进度，1页，列出待核实事项"),
    ("ad_video", "青色玻璃杯，单镜头，木桌自然光，不露脸"),
]:
    req = Request(scene=scene, brief=brief)
    name = "demo-val-" + scene
    rows.append(
        Sample(
            id=name,
            group_id=name,
            source="synthetic",
            split="validation",
            request=req,
            target=generate(req),
            reviewed=True,
            redacted=True,
            authorized=True,
            reason="合成模板对照，仅用于工程验证",
        )
    )
export(
    rows,
    LOCAL / "snapshots/demo-sft",
    tokenizer=tokenizer("qwen4"),
    budget=1024,
    token_identity=identity("qwen4"),
)
items = []
for i, product in enumerate(
    "棉布背包 竹编篮 金属笔筒 透明茶壶 黄色雨伞 灰色靠枕 木质相框 皮质手账 绿色台灯 蓝色帽子 红色水瓶 软木杯垫 黑色耳机 羊毛围巾 亚麻桌布 银色闹钟 紫色花盆 白色餐盘 旅行箱 橡木书架 棕色皮带 帆布鞋".split()
):
    req = Request(scene="ad_video", brief=f"{product}，单镜头，浅灰背景，固定机位，不露脸")
    name = f"pair-{i:02}"
    items.append(
        Sample(
            id=name,
            group_id=name,
            source="synthetic",
            split="train" if i < 18 else "validation",
            request=req,
            target=generate(req),
            authorized=True,
            redacted=True,
            reason="工程双候选",
        ).model_dump(mode="json", by_alias=True)
    )
write(LOCAL / "pair-input.jsonl", items)
