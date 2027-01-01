"""Freeze matched topic groups and a separate challenge set for P6.5."""

import json
from p6_fresh import (
    LOCAL,
    root as old,
    topics,
    check,
    sft,
    parent,
    offline,
    read,
    write,
    digest,
    Sample,
    Request,
    generate,
    audit,
)
from promptcraft.data import body
from promptcraft.data.pipeline import dialogs

root = LOCAL / "p65"
snapshot = LOCAL / "snapshots/p65"
runs = LOCAL / "runs"
grid = {
    "quality": (5e-6, 0.1, 1),
    "lr": (2e-5, 0.1, 1),
    "beta": (5e-6, 0.2, 1),
    "epochs": (5e-6, 0.1, 2),
}
train_tasks = {
    "ppt": [
        "调研进展，2页，已走访，数据尚未核对，不得给出结论",
        "阶段总结，3页，只有现场照片，不推断结果",
        "预算草案，1页，尚无报价，成本栏留空",
        "项目汇报，2页，已立项，尚未实施，区分计划与进展",
        "复盘，1页，只有访谈记录，不能假定效果",
        "工作简报，2页，已完成整理，尚未验收，注明状态",
    ],
    "ad_video": [
        "，两个镜头，先俯拍再侧拍，不加字幕",
        "，单镜头，机位固定，产品不动，白底",
        "，两个镜头，先平视再俯拍，纯色背景",
        "，两个镜头，先拍全貌再拍边缘，无标签无包装",
        "，单镜头，从正上方俯拍，桌面浅灰",
        "，两个镜头，先侧拍再正面平视，不出现手",
    ],
}
new = {
    "ppt": "蜂场迁移 楼顶蓄水 古井保护 坡道改建 校史编纂 水鸟普查 夜市垃圾 海堤加固 藻类调查 粮库防潮 深巷导视 社区菜园 盐田修复 隧道防漏 山村饮水 露台遮雨 山谷索桥 滨江自行车道 站台排水 戏服保管",
    "ad_video": "黄铜笔架 麻布窗帘 陶瓷油壶 竹片书签 木质风车 透明花洒 硅胶刮板 纸浆花器 珍珠发卡 不锈钢茶筛 树脂棋子 胡桃木鞋撑 水晶纸镇 树皮画框 藤编灯座 陶瓷蘸碟 松木书箱 金属圆规 碳纤维笔杆 灰毡电脑包",
}
test_tasks = {
    "ppt": [
        "周会，2页，现场走访结束，记录仍待核对，不写结论",
        "项目展示，3页，材料仅有现场照片，禁止评价成效",
        "费用清单，1页，报价未收到，金额请留白",
        "进展简报，1页，已获立项，执行尚未开始",
        "验收准备，2页，材料已整理，验收还没开始",
    ],
    "ad_video": [
        "，两个镜头，第一镜俯拍，第二镜侧拍，画面无字",
        "，单镜头，锁定机位，静物不动，白色背景",
        "，两个镜头，先从正面平视，再从正上方俯拍",
        "，两个镜头，从全景切到边缘特写，没有包装或标签",
        "，单镜头，俯拍，灰色背景，不出现手",
    ],
}


def freeze():
    check()
    used = [
        r["request"]["brief"]
        for n in ("pilot", "expanded", "pair-input")
        for r in read(LOCAL / (n + ".jsonl"))
    ]
    used.extend(w for words in topics.values() for w in words.split())
    rows = []
    votes = read(old / "votes.jsonl")
    for scene in new:
        subset = sorted(
            [r for r in votes if r["split"] == "train" and r["request"]["scene"] == scene],
            key=lambda r: r["id"],
        )
        for i, r in enumerate(subset):
            word = topics[scene].split()[int(r["id"].split("-")[-1])]
            assert r["request"]["brief"].startswith(word)
            req = Request(scene=scene, brief=word + train_tasks[scene][i % 6])
            rows.append(
                Sample(
                    id=r["id"],
                    group_id=r["group_id"],
                    request=req,
                    target=generate(req),
                    split="train",
                    source="synthetic",
                    reason=word,
                    tags=[f"task-{i%6}"],
                    authorized=True,
                    redacted=True,
                )
            )
        for i, w in enumerate(new[scene].split()):
            assert not any(w in b for b in used), w
            used.append(w)
            req = Request(scene=scene, brief=w + test_tasks[scene][i % 5])
            key = f"unseen-{scene}-{i}"
            rows.append(
                Sample(
                    id=key,
                    group_id=key,
                    request=req,
                    target=generate(req),
                    split="test",
                    source="synthetic",
                    reason=w,
                    tags=[f"task-{i%5}"],
                    authorized=True,
                    redacted=True,
                )
            )
    validation = [Sample.model_validate(r) for r in votes if r["split"] == "validation"]
    errors = audit(rows + validation)["errors"]
    if errors:
        raise ValueError(errors)
    assert len(rows) == 124 and len(validation) == 20
    root.mkdir()
    for split in ("train", "test", "validation"):
        write(
            root / (split + ".jsonl"),
            [
                r.model_dump(mode="json", by_alias=True)
                for r in rows + validation
                if r.split == split
            ],
        )
    write(
        root / "plan.json",
        [
            dict(
                parent=parent,
                grid=grid,
                selection="highest validation accuracy, then lowest unscaled negative mean margin, then grid order",
                hashes={p.name: digest(p) for p in root.glob("*.jsonl")},
            )
        ],
    )


def verify():
    check()
    (plan,) = read(root / "plan.json")
    assert plan["parent"] == parent and plan["grid"] == {k: list(v) for k, v in grid.items()}
    for name, h in plan["hashes"].items():
        assert digest(root / name) == h


def decode(model, tok, rows, name, *, dest=root, batch=12):
    from promptcraft.training.validation import inputs
    from p6_compare import inspect
    import torch

    rows = sorted(rows, key=lambda r: (r.request.scene, len(r.target.blocks)))
    out = []
    for start in range(0, len(rows), batch):
        part = rows[start : start + batch]
        feats = [inputs(tok, r.request, body.PROTOCOL) for r in part]
        width = max(len(ids) for _, _, ids in feats)
        x = torch.tensor(
            [[tok.pad_token_id] * (width - len(ids)) + ids for _, _, ids in feats],
            device=model.device,
        )
        with torch.inference_mode():
            ys = model.generate(
                input_ids=x,
                attention_mask=x.ne(tok.pad_token_id),
                max_new_tokens=min(320, 1024 - width),
                do_sample=False,
                use_cache=True,
                pad_token_id=tok.pad_token_id,
                **body.decoding(width),
            )
        for r, (base, _, _), y in zip(part, feats, ys[:, width:].tolist()):
            eos = tok.eos_token_id in y
            if eos:
                y = y[: y.index(tok.eos_token_id) + 1]
            raw = tok.decode(y, skip_special_tokens=True)
            strict, error = inspect(r, base, raw)
            out.append(
                dict(
                    id=r.id,
                    brief=r.request.brief,
                    scene=r.request.scene,
                    task=r.tags[0],
                    raw=raw,
                    strict=strict,
                    error=error,
                    eos=eos,
                    tokens=len(y),
                )
            )
        print(name, len(out), sum(not r["error"] for r in out), flush=True)
    write(dest / (name + ".jsonl"), out)


if __name__ == "__main__":
    offline()
    if not root.exists():
        freeze()
    verify()
    from promptcraft.training.preference_trainer import source
    from promptcraft.generators.runtime import load_base, tokenizer
    from peft import PeftModel

    model = PeftModel.from_pretrained(
        load_base("qwen4")[0], source(sft, "qwen4", []), local_files_only=True
    ).eval()
    decode(
        model,
        tokenizer("qwen4"),
        [Sample.model_validate(r) for r in read(root / "train.jsonl")],
        "drafts",
    )
