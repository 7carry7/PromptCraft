"""Additional transfer set, fixed before selection. No training labels."""

from p66_data import Sample, Request, generate, prior
from p67_data import rows, cf, LOCAL, root, read, write, digest

prompts = {
    "ppt": [
        "冷库巡检值班交接，1页，左边写已查项，右边留给接班人签字",
        "校车改线征求意见，2页，先列备选线路，再列家长疑问，别替家长表态",
        "耳机返修月报，1页，只有故障分类，没有数量，不画占比图",
        "石刻拓印课，2页，开场用提问，末页留作课堂练习",
        "温室换膜申请，1页，经费还在审批中，别写成已获批",
        "星空摄影展复盘，2页，第一页只放展名，第二页预留观众反馈区",
        "无人柜补货说明，1页，把操作步骤排成从上到下的流程",
        "陶笛社招新，1页，预留报名二维码的位置，不写截止时间",
        "楼道隔音改造，2页，先放改造前照片占位，再放方案草图占位",
        "旧衣回收点调整，1页，用表格并排比较原地址和新地址，地址待提供",
    ],
    "ad_video": [
        "紫色雨靴，单镜头，从鞋底摇到靴口，别拍到人",
        "磨砂糖罐，两个镜头，第一镜盖子关着，第二镜盖子打开",
        "橡木书挡，单镜头，放在画面最左边，右边留白",
        "蓝釉饭碗，单镜头，镜头不动，让碗原地缓慢旋转",
        "手缝布偶，两个镜头，只拍背面，先远后近",
        "纸质灯罩，单镜头，先暗后亮，商品一直在原位",
        "黑色胶靴，单镜头，低机位仰拍，背景不要出现文字",
        "银色袖扣，两个镜头，先拍倒影，再拍实物",
        "橙色水壶，单镜头，只允许相机往左平移，不要拉近",
        "竹编果盘，两个镜头，先空盘，随后盘里放一颗苹果",
    ],
}


def samples():
    for scene, items in prompts.items():
        for i, text in enumerate(items):
            key = f"transfer-{scene}-{i}"
            req = Request(scene=scene, brief=text)
            target = generate(req)
            assert len(target.blocks) == (2 if "2页" in text or "两个镜头" in text else 1), text
            yield Sample(
                id=key,
                group_id=key,
                source="synthetic",
                request=req,
                target=target,
                split="test",
                tags=["transfer"],
                reason="按题中明确的内容、方位和先后要求检查，不补写无来源的事实",
            )


def transfer():
    path = root / "transfer.jsonl"
    assert read(root / "transfer.json") == [digest(path)]
    return rows(path)


if __name__ == "__main__":
    old = [
        r.request.brief
        for p in [
            LOCAL / "expanded.jsonl",
            prior / "test.jsonl",
            *(cf / (s + ".jsonl") for s in ("train", "validation", "test")),
        ]
        for r in rows(p)
    ]
    for r in samples():
        assert all(r.request.brief[:4] not in b for b in old), r.id
    write(root / "transfer.jsonl", [r.model_dump(mode="json", by_alias=True) for r in samples()])
    write(root / "transfer.json", [digest(root / "transfer.jsonl")])
    print(len(transfer()))
