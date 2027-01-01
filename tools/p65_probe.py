"""Secondary diagnostic only. No challenge labels enter training or model selection."""

from p65_data import body, verify, root, read, write, Sample
from promptcraft.data.chat import encode, compact, prompt

# Two alternatives per task type. Each (good,bad) changes one explicit requirement.
cases = {
    "ppt": [
        (
            ["按地点归纳{}走访安排，注明走访结束。", "记录核查状态填为【】，不附项目结论。"],
            [("有待确认", "确认无误"), ("复核中", "已复核")],
        ),
        (
            ["用{}现场照片作封面。", "并排放置已有细节照片。", "末页图注【】。"],
            [("介绍画面内容", "评价项目收益"), ("说明现场位置", "肯定实施效果")],
        ),
        (
            ["制作{}清单，报价尚未收到，金额单元格【】。"],
            [("暂时空着", "暂填估值"), ("保留空白", "填入均价")],
        ),
        (
            ["{}简报用阶段卡区分立项与执行，前者获批，后者【】。"],
            [("尚待开展", "正在开展"), ("未动工", "已动工")],
        ),
        (
            ["列出{}材料并勾选整理完成。", "用状态条注明验收【】。"],
            [("还未开始", "已经开始"), ("等待启动", "顺利结束")],
        ),
    ],
    "ad_video": [
        (
            ["从【】拍摄{}，画面不加字。", "换到侧面，保留轮廓。"],
            [("顶部向下", "底部向上"), ("正上方", "正下方")],
        ),
        (["白色背景，{}不动，摄影机【】。"], [("固定不动", "缓慢移动"), ("原位锁定", "向前滑动")]),
        (
            ["正面对准{}平视拍摄。", "切到【】，拍摄整体轮廓。"],
            [("顶部俯视", "底部仰视"), ("正上方俯拍", "正前方平拍")],
        ),
        (
            ["全景展示{}。", "用特写突出边缘的【】。"],
            [("材质纹路", "标签文字"), ("轮廓线条", "包装图案")],
        ),
        (
            ["俯视灰色背景上的{}，【】。"],
            [("双手留在画外", "双手进入画面"), ("避开操作的手", "拍到操作的手")],
        ),
    ],
}


def build():
    verify()
    pairs = []
    for obj in read(root / "test.jsonl"):
        r = Sample.model_validate(obj)
        texts, variants = cases[r.request.scene][int(r.tags[0][-1])]
        variants = variants[(int(r.id.split("-")[-1]) // 5) % 2]
        sides = []
        for word in variants:
            answer = compact(
                {
                    b.id: t.format(r.reason).replace("【】", word)
                    for b, t in zip(r.target.blocks, texts, strict=True)
                }
            )
            body.restore(r.request, r.target, answer)
            sides.append(answer)
        assert sides[0] != sides[1]
        pairs.append(dict(id=r.id, scene=r.request.scene, answers=sides))
    dest = root / "challenge.jsonl"
    if not dest.exists():
        write(dest, pairs)
    assert read(dest) == pairs
    return pairs


def score(model, tok, rows, name):
    import torch

    dest = root / ("score-" + name + ".jsonl")
    pairs = build()
    if dest.exists():
        return
    out = []
    with torch.inference_mode():
        for r, pair in zip(rows, pairs, strict=True):
            assert pair["id"] == r.id
            messages = body.messages(prompt(r.request, r.target))
            encoded = [
                encode(tok, messages, [{"role": "assistant", "content": answer}])
                for answer in pair["answers"]
            ]
            n = max(len(ids) for ids, _ in encoded)
            assert n <= 1024
            x = torch.tensor(
                [ids + [tok.pad_token_id] * (n - len(ids)) for ids, _ in encoded],
                device=model.device,
            )
            labels = torch.tensor(
                [y + [-100] * (n - len(y)) for _, y in encoded], device=model.device
            )
            keep = max(sum(v != -100 for v in y) for _, y in encoded)
            logits = model(
                input_ids=x[:, :-1],
                attention_mask=x[:, :-1].ne(tok.pad_token_id),
                use_cache=False,
                logits_to_keep=keep,
            ).logits.float()
            y = labels[:, -keep:]
            loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), y, reduction="none")
            a, b = (-loss.sum(-1)).tolist()
            out.append(dict(id=r.id, scene=r.request.scene, good=a, bad=b, margin=a - b))
    write(dest, out)
    print(name, "challenge", sum(r["margin"] > 0 for r in out), flush=True)


if __name__ == "__main__":
    build()
