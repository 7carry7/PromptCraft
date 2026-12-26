from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True, allow_inf_nan=False)


class Material(Model):
    id: str
    mode: Literal["inline_text", "downstream_attachment"]
    description: str


class Block(Model):
    schema_version: Literal["1.0"] = "1.0"
    id: str = Field(pattern=r"^[ps]\d+(?:-\d+)?$")
    title: str = Field(min_length=1)
    text: str = Field(min_length=1)
    pages: tuple[int, int] | None = None
    duration_s: float | None = Field(None, gt=0)

    @model_validator(mode="after")
    def check_unit(self):
        if (self.pages is None) == (self.duration_s is None) or not self.text.strip():
            raise ValueError("每块须有正文和唯一的页码或时长")
        if self.pages and not 1 <= self.pages[0] <= self.pages[1]:
            raise ValueError("页码区间无效")
        return self


Scene = Literal["ppt", "ad_video"]


class Result(Model):
    schema_version: Literal["1.0"] = "1.0"
    status: Literal["ready", "clarify", "draft"]
    questions: list[str] = Field(default_factory=list, max_length=2)
    assumptions: list[str] = []
    global_text: str = Field("", alias="global")
    blocks: list[Block] = []
    notes: list[str] = []
    choices: list[str] = []
    subtitle: str = ""
    settings: dict = {}
    sources: dict[str, str] = {}
    protected: list[str] = []

    @model_validator(mode="after")
    def unique(self):
        if len({b.id for b in self.blocks}) != len(self.blocks):
            raise ValueError("块编号重复")
        if self.status == "ready" and (self.questions or self.choices or not self.blocks):
            raise ValueError("未决问题或缺少正文")
        return self


class Request(Model):
    schema_version: Literal["1.0"] = "1.0"
    scene: Scene
    action: Literal["create", "rewrite", "revise"] = "create"
    brief: str = ""
    target_profile: str | None = None
    constraints: dict = {}
    preferences: dict = {}
    project: dict = {}
    facts: list[str] = []
    forbidden: list[str] = []
    materials: list[Material] = []
    previous: Result | None = None
    old_text: str = ""
    edit_ids: list[str] = []
    replacement: str | None = None
    skip: bool = False
    choice: Literal[1, 2] | None = None
    confirmed_scope: bool = False


def millis(value):
    from decimal import Decimal, InvalidOperation
    try:
        n = Decimal(str(value)) * 1000
        if n.is_finite() and 0 < n <= 86400000 and n == int(n):
            return int(n)
    except InvalidOperation:
        pass
    raise ValueError("时长需为正数，最多三位小数，最长 24 小时")


def seconds(ms):
    return f"{ms / 1000:.3f}".rstrip("0").rstrip(".")


def page_id(a, b):
    return f"p{a}" if a == b else f"p{a}-{b}"


def validate(result: Result, scene: Scene):
    """以归一化参数核对结构，逐镜核对受保护的原文。"""
    if not result.blocks:
        if result.status == "ready":
            raise ValueError("没有可交付内容")
        return
    cfg = result.settings
    required = ("pages",) if scene == "ppt" else ("duration_s", "shot_count")
    if any(key not in cfg for key in required):
        raise ValueError("旧稿缺少页数或时长，请检查场景和旧稿格式")
    if scene == "ppt":
        expected = cfg.get("page", 1)
        for block in result.blocks:
            if not block.pages or block.pages[0] != expected or block.id != page_id(*block.pages):
                raise ValueError("页码不连续或编号错误")
            expected = block.pages[1] + 1
        if expected != cfg.get("page", cfg["pages"]) + 1:
            raise ValueError("总页数不符")
        texts = [result.global_text]
    else:
        if [b.id for b in result.blocks] != [f"s{i+1}" for i in range(cfg["shot_count"])]:
            raise ValueError("镜头编号或数量不符")
        if sum(millis(b.duration_s) for b in result.blocks) != millis(cfg["duration_s"]):
            raise ValueError("镜头总时长不符")
        texts = [b.text for b in result.blocks]
    if any(item not in text for text in texts for item in result.protected):
        raise ValueError("不能移除主体、已知事实或禁止项，请保留原有约束")


def label(block):
    if block.pages:
        a, b = block.pages
        return f"第 {a} 页" if a == b else f"第 {a}–{b} 页"
    return f"镜头 {block.id[1:]}"


def render(result: Result):
    if not result.blocks:
        return ""
    parts = [result.global_text] if result.global_text else []
    cursor = 0
    for b in result.blocks:
        name = label(b)
        if b.duration_s:
            end = cursor + millis(b.duration_s)
            if len(result.blocks) == 1:
                return b.text
            name += f" · {seconds(cursor)}–{seconds(end)} 秒"
            cursor = end
        parts.append(f"{name} · {b.title}\n{b.text}")
    return "\n\n".join(parts)
