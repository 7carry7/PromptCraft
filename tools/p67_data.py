"""Frozen continuation ablations. Only training positives change."""

import random
from p67_train import root, data, cf, LOCAL, read, write, digest, check66, offline, snap
from p66_data import Sample, generate, body, compact, specs, words, audit, export, prior, dialogs

variants = {
    "ppt": [
        (
            "用一条进度线说明@的两个节点，立项处注明已批准，实施处注明#。",
            "@的立项手续已获批准。把执行状态‘#’放在标题下方，附上资料出处栏。",
        ),
        (
            "在@材料目录旁注明整理完毕，留出档案编号栏。|单列验收进度，醒目标记‘#’，未提供的日期留空。",
            "@资料已完成整理。以清单展示文件名称和对应出处。|把‘#’作为本页结论，下方预留相关凭证的位置。",
        ),
        (
            "为@制作预算表，项目与金额逐行对应，#。表下注明尚无报价。",
            "页首说明@报价尚缺，正文用两列排列费用项和金额，#，不添加估算值。",
        ),
        (
            "用简短标题说明@走访已结束，以下按地点排列原始记录。|突出核对进度‘#’，另设一栏用于追溯来源。",
            "按日期梳理@的走访过程，页尾注明走访结束。|列出记录清单，在表头旁标注‘#’，未提供的信息留空。",
        ),
        (
            "在首页介绍@的范围和目标，缺少的资料留空。|把风险与可能影响逐行对应，未经证实的内容另作标记。|按时间顺序排出计划，日期以已有安排为准。",
            "用短段落概括@的项目背景，旁列已知目标。|用清单呈现风险，逐项附上判断依据。|分阶段说明后续计划，预留负责人和时间两栏。",
        ),
    ],
    "ad_video": [
        (
            "机位移到@正上方，垂直俯拍，四周适当留白。|以侧面视角平拍@，让轮廓与背景清楚分离。",
            "从顶部向下俯拍@，用柔光呈现全貌。|在侧面架设相机，平视拍下@的侧面形态。",
        ),
        ("白底衬托@，#，焦点落在商品前缘。", "采用纯白布景，让@处于画面中部。#，不要遮挡商品。"),
        (
            "@保持静止，#，以漫射光柔化阴影。",
            "在素色背景前摆好@并使其保持不动。#，焦点始终落在产品上。",
        ),
        (
            "将@放在灰桌上，采用#的角度，控制边缘留白。",
            "以灰色桌面衬托@，相机从#的角度取景，突出轮廓。",
        ),
        (
            "用全景展示@，以#衬托商品，保留完整外形。|沿用原背景，用近距离特写拍摄表面质感。",
            "#下拍摄@全景，让主体与背景有清晰的分界。|取局部细节，在相同光线和背景下呈现边缘纹理。",
        ),
    ],
}


def vary(r):
    _, scene, n, side = r.id.split("-")
    i = int(n)
    style = i // 5 % 3
    if style == 0:
        return r
    axis, _, _, pair, _, _ = specs[scene][i % 5]
    lines = (
        variants[scene][i % 5][style - 1]
        .replace("@", words[scene].split()[i])
        .replace("#", pair[int(side)])
        .split("|")
    )
    if axis == "顺序" and side == "1":
        lines[-2:] = lines[-2:][::-1]
    base = generate(r.request)
    target = body.restore(
        r.request, base, compact({b.id: t for b, t in zip(base.blocks, lines, strict=True)})
    )
    return r.model_copy(update={"target": target, "template": "varied-v1"})


def rows(p):
    return [Sample.model_validate(r).model_copy(update={"rejected": None}) for r in read(p)]


def generic(split, n):
    rng = random.Random(42)
    pool = rows(LOCAL / "expanded.jsonl")
    return [
        r
        for s in specs
        for r in rng.sample(
            [
                r
                for r in pool
                if r.split == split and r.request.action == "create" and r.request.scene == s
            ],
            n,
        )
    ]


def arm(k):
    pool = iter(generic("train", 20))
    for r in rows(cf / "train.jsonl"):
        if k in ("replay", "both") and int(r.id.split("-")[2]) >= 15:
            yield next(pool)
        else:
            yield vary(r) if k in ("varied", "both") else r


def dev():
    return rows(cf / "validation.jsonl") + generic("validation", 10)


files = [LOCAL / "expanded.jsonl", prior / "test.jsonl", cf / "test.jsonl", cf / "plan.json"]
arms = ("varied", "replay", "both")


def hashes():
    return {
        str(p.relative_to(LOCAL)): digest(p)
        for p in files + [data(k) / "manifest.json" for k in arms]
    }


def verify():
    check66()
    (plan,) = read(root / "plan.json")
    assert hashes() == plan["hashes"] and plan["dev"] == [r.id for r in dev()]
    for k in arms:
        assert digest(data(k) / "validation-sft.jsonl") == digest(
            snap["sft"] / "validation-sft.jsonl"
        )
        assert read(data(k) / "train-sft.jsonl") == [dialogs(r) for r in arm(k)]
        (manifest,) = read(data(k) / "manifest.json")
        assert all(digest(data(k) / f) == h for f, h in manifest["hashes"].items())
    return plan


def freeze():
    check66()
    from promptcraft.generators.runtime import tokenizer, identity

    tok = tokenizer("qwen4")
    root.mkdir(exist_ok=True)
    hold = dev() + rows(prior / "test.jsonl") + rows(cf / "test.jsonl")
    assert len({r.request.brief for r in hold}) == 120
    for k in arms:
        train = list(arm(k))
        assert not {r.group_id for r in train} & {r.group_id for r in hold}
        assert not {r.request.brief for r in train} & {r.request.brief for r in hold}
        batch = train + dev()[:20]
        errors = audit(batch)["errors"]
        if errors:
            raise ValueError(errors)
        if not data(k).exists():
            info = export(
                batch, data(k), tokenizer=tok, budget=1024, token_identity=identity("qwen4")
            )
            assert info["count"] == 120
        print(k, len(train))
    write(
        root / "plan.json",
        [
            dict(
                hashes=hashes(),
                dev=[r.id for r in dev()],
                seed=42,
                rank="maximize valid EOS without echo or repeat4 >= .2 and required contrast cue on CF, then minimize degeneracies then mean repeat4",
                replay="40 create train rows replace last two pairs per axis",
            )
        ],
    )
    verify()


if __name__ == "__main__":
    offline()
    freeze()
