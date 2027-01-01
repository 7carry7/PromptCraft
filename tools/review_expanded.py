"""Print changed spans, or apply explicitly supplied votes to that exact review sheet."""

import argparse
from promptcraft.paths import LOCAL
from promptcraft.data.pipeline import read, write, digest
from promptcraft.training.preferences import preferences

REASONS = {
    "a": "给出明确的操作、构图或交付方式",
    "b": "明确对照口径、证据来源或缺失处理",
    "c": "更精简，避免重复约束或额外要求",
    "d": "另一侧引入无依据的细节或不符合原要求",
    "e": "更贴合指定主题或镜头内容",
    "t": "两侧信息量相当，未见稳定优势",
    "x": "两侧均不合适或缺少可执行内容",
}


def apply(rows, codes):
    if len(rows) != len(codes):
        raise ValueError((len(rows), len(codes)))
    for r, code in zip(rows, codes):
        if code in ("t", "x"):
            r["vote"] = "tie" if code == "t" else "neither"
        elif len(code) == 2 and code[0] in "lr" and code[1] in "abcde":
            r["vote"] = "left" if code[0] == "l" else "right"
        else:
            raise ValueError(code)
        r.update(reason="合成文本助手复核：" + REASONS[code[-1]], reviewed=True)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--codes")
    p.add_argument("--supplement", action="store_true")
    args = p.parse_args()
    root = LOCAL / "runs/large-pairs"
    if args.supplement:
        root = root / "supplement"
    sheet = root / "review.jsonl"
    rows = read(sheet)
    if not args.codes:
        print(digest(sheet))
        for i, r in enumerate(rows):
            print(
                i,
                r["id"].replace("dual-expand-", ""),
                r["request"]["brief"],
                *r["differences"],
                sep="|",
            )
    else:
        from pathlib import Path

        sha, *codes = Path(args.codes).read_text("utf-8-sig").split()
        if sha != digest(sheet):
            raise ValueError("评审队列变化")
        dest = root / "rated"
        write(dest / "review.jsonl", apply(rows, codes))
        write(dest / "private/pairs.jsonl", read(root / "private/pairs.jsonl"))
        preferences(dest, root / "votes.jsonl")
