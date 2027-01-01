"""Paired, reversible instructions. Each answer also occurs as a negative on the opposite brief."""

from p65_data import (
    LOCAL,
    offline,
    sft,
    parent,
    read,
    write,
    digest,
    Sample,
    Request,
    generate,
    audit,
    body,
    root as prior,
)
from promptcraft.data.pipeline import dialogs, export
from promptcraft.data.chat import compact
from pathlib import Path

root = LOCAL / "p66"
runs = LOCAL / "runs"
paths = {
    "M1": sft,
    "P6": runs / "p6-fresh",
    "P65": runs / "p65-beta",
    **{k: runs / ("p66-" + k) for k in ("sft", "dpo", "mixed")},
}
snap = {k: LOCAL / "snapshots" / ("p66-" + k) for k in ("sft", "dpo")}
words = {
    "ppt": """芦苇湿地 农机保养 渔船登记 林下步道 粮站改造 古籍编目 滑坡监测 净水设备 村口照明 社区托育
麦田排涝 草原防火 蜜蜂授粉 堤坝巡查 港区引航 公园长椅 古道修缮 站房通风 海水淡化 森林防虫
船闸维护 家谱整理 书库扩建 河滩绿化 人行天桥
水塔翻修 展厅采光 沙滩巡护 沼气利用 天台隔热
屋檐修缮 运河清障 矿区复绿 淡水养殖 果蔬保鲜 山路养护 藏书搬迁 观景台加固 山区网络 园区接驳""",
    "ad_video": """白瓷漏斗 青铜铃铛 石制杯垫 木质托架 毛毡笔套 麻绳篮子 铝合金直尺 搪瓷油壶 黄铜摆件 亚克力名片架
竹制药盒 木质毛刷 棉麻零钱包 冰裂纹花瓶 琉璃珠子 陶瓷水滴 银色笔筒 树脂项链 竹编扇子 皮革表盒
纸质信封 棉质方巾 丝绸发带 木质镇纸 瓷制筷笼
楠木茶盘 搪瓷托盘 白瓷水勺 铝制笔帽 手工书套
木纹餐碟 竹制笔架 铜制茶匙 竹节钢笔 棉布餐垫 贝壳耳钉 藤制杯套 亚麻桌垫 软木瓶塞 玻璃印台""",
}
# Same semantic axes, held-out phrasing. Each pair is a single change in requirements.
specs = {
    "ppt": [
        (
            "立项",
            "进度简报，1页，已立项，",
            "仅用1页交代立项后的执行情况，项目已批准，",
            ("尚未实施", "已经实施"),
            ("执行还没启动", "已进入执行阶段"),
            ["展示@立项进度，按立项与实施分两栏，分别标注‘已立项’和‘#’。"],
        ),
        (
            "验收",
            "工作汇报，2页，材料已整理，",
            "用2页汇报资料归档和验收，整理已结束，",
            ("验收未开始", "验收已完成"),
            ("还没有启动验收", "已完成验收工作"),
            [
                "按类别列出@已整理的资料，右侧预留原始文件索引。",
                "用状态卡标明‘#’，下方只列有记录的事项。",
            ],
        ),
        (
            "金额",
            "预算清单，1页，缺少报价，",
            "制作1页费用表，还未收到报价，",
            ("金额栏留空", "金额栏标待询价"),
            ("金额格内什么也不填", "在金额格填入‘待询价’"),
            ["展示@费用清单，左列项目名称，右列金额。#，表外说明报价尚未收到。"],
        ),
        (
            "核对",
            "调查周报，2页，走访结束，",
            "调研走访已结束，请用2页报告进度，",
            ("记录待核对", "记录已核对"),
            ("走访记录仍未核验", "走访记录已核验完毕"),
            [
                "展示@走访记录，按地点和时间分列，标注走访已完成。",
                "用表格列出记录来源，状态列标为‘#’，不推测调查结果。",
            ],
        ),
        (
            "顺序",
            "项目介绍，3页，",
            "项目汇报，3页，首页放概况，",
            ("概况后先列风险再列计划", "概况后先列计划再列风险"),
            ("其后依次为风险、计划", "其后依次为计划、风险"),
            [
                "概述@项目范围，仅依据提供的资料列出目标。",
                "按影响分栏梳理风险，未确认项标为待核实。",
                "用时间轴展示计划，未确定的日期留空。",
            ],
        ),
    ],
    "ad_video": [
        (
            "顺序",
            "，两个镜头，",
            "，拍两个镜头，镜头顺序为",
            ("先俯拍后侧拍", "先侧拍后俯拍"),
            ("从正上方向下拍，再换到侧面拍", "从侧面拍，再从正上方向下拍"),
            [
                "从正上方垂直俯拍@，居中呈现整体轮廓，侧光勾出边缘。",
                "从侧面平拍@，保持背景与光线一致，聚焦侧面细节。",
            ],
        ),
        (
            "手部",
            "，单镜头，白底，",
            "，纯白背景，只拍一个镜头，",
            ("双手不入镜", "手从右侧入镜"),
            ("全程不得拍到手", "画面右边伸进一只手"),
            ["白色背景，正面平视@，#，保持主体清晰完整。"],
        ),
        (
            "运动",
            "，单镜头，商品不动，",
            "，产品静置，一个镜头拍完，",
            ("机位固定不移动", "镜头缓慢推近"),
            ("摄影机位置全程锁定", "让摄影机逐渐靠近产品"),
            ["将@静置在画面中央，#，柔和侧光照亮主体。"],
        ),
        (
            "角度",
            "，单镜头，灰色桌面，",
            "，置于灰桌上，只用一个镜头，",
            ("垂直俯拍", "正面平视"),
            ("由正上方朝下拍", "对准正面以水平视角拍"),
            ["灰色桌面上摆放@，#，保持画面稳定，完整呈现商品。"],
        ),
        (
            "背景",
            "，两个镜头，先全景后细节，",
            "，全景切到细节，共两个镜头，",
            ("纯白背景", "纯黑背景"),
            ("背景一律用白色", "背景一律用黑色"),
            [
                "将@置于#前，全景交代主体位置，侧光勾勒外形。",
                "保持上一镜布景，切至边缘特写，展现原有纹理。",
            ],
        ),
    ],
}


def dataset():
    used = [
        r["request"]["brief"]
        for p in [
            *(LOCAL / (n + ".jsonl") for n in ("expanded", "pilot", "pair-input")),
            LOCAL / "p6-fresh/input.jsonl",
            LOCAL / "p6-fresh/test.jsonl",
            prior / "test.jsonl",
        ]
        for r in read(p)
    ]
    seen = set()
    for scene, subjects in words.items():
        assert len(subjects.split()) == 40
        for i, w in enumerate(subjects.split()):
            assert w not in seen and not any(w in b for b in used), w
            seen.add(w)
            split = "train" if i < 25 else "validation" if i < 30 else "test"
            axis, stem, teststem, pair, testpair, answers = specs[scene][i % 5]
            group = f"cf-{scene}-{i}"
            for side in (0, 1):
                req = Request(
                    scene=scene,
                    brief=w + (teststem + testpair[side] if split == "test" else stem + pair[side]),
                )
                base = generate(req)

                def answer(n):
                    lines = [s.replace("@", w).replace("#", pair[n]) for s in answers]
                    if axis == "顺序" and n:
                        lines[-2:] = lines[-2:][::-1]
                    return body.restore(
                        req,
                        base,
                        compact({b.id: t for b, t in zip(base.blocks, lines, strict=True)}),
                    )

                yield Sample(
                    id=f"{group}-{side}",
                    group_id=group,
                    request=req,
                    target=answer(side) if split != "test" else base,
                    rejected=answer(1 - side) if split != "test" else None,
                    split=split,
                    source="synthetic",
                    reviewed=split != "test",
                    authorized=True,
                    redacted=True,
                    template="counterfactual-v1",
                    tags=["preference-text", axis],
                    reason=f"{axis}要求为{pair[side]}，反向答案违背该要求",
                )


def verify():
    (plan,) = read(root / "plan.json")
    for k, h in plan["hashes"].items():
        if digest(root / k) != h:
            raise ValueError(k)
    for name, d in snap.items():
        assert digest(d / "manifest.json") == plan["snapshots"][name]
    assert digest(sft / "adapter/adapter_model.safetensors") == parent
    return plan


def freeze():
    rows = list(dataset())
    errors = audit(rows)["errors"]
    if errors:
        raise ValueError(errors)
    data = [r for r in rows if r.split != "test"]
    for a, b in zip(data[::2], data[1::2]):
        x, y = [body.project(dialogs(r)) for r in (a, b)]
        assert (
            a.group_id == b.group_id
            and x["prompt"] != y["prompt"]
            and x["chosen"] == y["rejected"]
            and x["rejected"] == y["chosen"]
        )
    from promptcraft.generators.runtime import tokenizer, identity

    tok = tokenizer("qwen4")
    root.mkdir()
    for split in ("train", "validation", "test"):
        write(
            root / (split + ".jsonl"),
            [r.model_dump(mode="json", by_alias=True) for r in rows if r.split == split],
        )
    for stage, path in snap.items():
        samples = (
            data if stage == "dpo" else [r.model_copy(update={"rejected": None}) for r in data]
        )
        info = export(samples, path, tokenizer=tok, budget=1024, token_identity=identity("qwen4"))
        assert info["count"] == 120
    write(
        root / "plan.json",
        [
            dict(
                parent=parent,
                hashes={p.name: digest(p) for p in root.glob("*.jsonl")},
                snapshots={k: digest(p / "manifest.json") for k, p in snap.items()},
                primary="both directions obey the requested contrast and pass compatible validation",
                secondary="strict format, single-side compliance, P65 regression",
                seed=42,
            )
        ],
    )
    verify()


if __name__ == "__main__":
    offline()
    freeze()
