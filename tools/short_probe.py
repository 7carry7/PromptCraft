"""Five isolated synthetic, one-page instructions for the SFT format probe."""

from promptcraft.paths import LOCAL, offline
from promptcraft.core.models import Request
from promptcraft.core.engine import generate
from promptcraft.data.pipeline import Sample, export
from promptcraft.generators.runtime import tokenizer, identity

offline()
rows = []
for i, topic in enumerate(["校园绿化", "旧书回收", "场馆维修", "步道维护", "照明改造"]):
    req = Request(scene="ppt", brief=f"{topic}项目进展，1页")
    result = generate(req)
    result.notes = []
    result.assumptions = []
    result.global_text = f"制作1页{topic}项目进展汇报。"
    result.blocks[0].title = "项目进展"
    result.blocks[0].text = "分栏列出已完成事项和下一步计划，缺少依据处标待核实。"
    name = f"short-{i}"
    rows.append(
        Sample(
            id=name,
            group_id=name,
            request=req,
            target=result,
            source="synthetic",
            split="train",
            authorized=True,
            reviewed=True,
            redacted=True,
            tags=["overfit-only"],
            reason="短格式工程探针",
        )
    )
export(
    rows,
    LOCAL / "snapshots/short",
    tokenizer=tokenizer("qwen4"),
    budget=512,
    token_identity=identity("qwen4"),
)
