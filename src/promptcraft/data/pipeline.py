import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Literal

from pydantic import Field, StrictBool

from ..core.engine import generate
from ..core.models import Model, Request, Result, validate
from ..paths import LOCAL
from ..storage.store import Store
from .chat import compact, completion, encode, merge, prompt


class Sample(Model):
    id: str = Field(min_length=1)
    group_id: str = Field(min_length=1)
    source: Literal["synthetic", "history", "manual", "functional"]
    split: Literal["train", "validation", "test", "functional"] | None = None
    request: Request
    target: Result
    rejected: Result | None = None
    parent: str | None = None
    history_id: str | None = None
    reviewed: StrictBool = False
    authorized: StrictBool = False
    redacted: StrictBool = False
    deleted: StrictBool = False
    template: str = "B1-0.2"
    reason: str
    tags: list[str] = []


def read(path):
    return [json.loads(s) for s in Path(path).read_text("utf-8-sig").splitlines() if s.strip()]


def write(path, rows):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf8") as f:
        for row in rows:
            f.write(compact(row) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def history_rows(store):
    for item in store.history(training=True):
        record = store.record(item["id"])
        for version in record["versions"]:
            if not any(c["confirmed"] and not c["block"] for c in version["copies"]):
                continue
            request = version["request"]
            if request.get("action") == "revise" and version["parent"]:
                request["previous"] = next(
                    v["result"] for v in record["versions"] if v["id"] == version["parent"]
                )
            yield Sample(
                id=version["id"],
                group_id=item["id"],
                history_id=item["id"],
                source="history",
                request=request,
                target=version["result"],
                reason=version["reason"] or "待核对最终稿",
                template=(version.get("trace") or {}).get("actual", record["generator"]),
            ).model_dump(mode="json", by_alias=True)


def assign(rows, seed=42):
    groups = defaultdict(list)
    for s in rows:
        groups[s.group_id].append(s)
    rng = random.Random(seed)
    pools = defaultdict(list)
    for group, items in sorted(groups.items()):
        locked = {x.split for x in items if x.split}
        if len(locked) > 1:
            raise ValueError(f"{group} 跨集合")
        if locked:
            for x in items:
                x.split = next(iter(locked))
        else:
            pools[items[0].request.scene].append(group)
    for pool in pools.values():
        rng.shuffle(pool)
        n = len(pool)
        for i, group in enumerate(pool):
            split = (
                "train"
                if i < max(1, round(n * 60 / 95))
                else "validation" if i < round(n * 75 / 95) else "test"
            )
            for s in groups[group]:
                s.split = split


def audit(rows):
    ids = {s.id: s for s in rows}
    errors, similar, seen, groups = [], [], {}, {}
    coverage = Counter()
    for s in rows:
        key = (s.request.scene, s.split)
        coverage[str(key)] += 1
        for tag in s.tags:
            coverage[s.request.scene + "/" + tag] += 1
        if ids[s.id] is not s:
            errors.append(s.id + " ID 重复")
        if groups.setdefault(s.group_id, s.split) != s.split:
            errors.append(s.id + " 同组跨集")
        if s.source == "functional" or s.split == "functional":
            errors.append(s.id + " 功能样例隔离")
        if s.parent:
            parent = ids.get(s.parent)
            if (
                not parent
                or parent.group_id != s.group_id
                or parent.split != s.split
                or s.split != "train"
            ):
                errors.append(s.id + " 增强样本必须继承训练组")
        if s.rejected and (s.split == "test" or s.rejected == s.target):
            errors.append(s.id + " 无效偏好对")
        text = s.request.brief + "\n" + s.request.old_text
        norm = re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())
        for other, ref in seen.items():
            if norm == other and s.split != ref.split:
                errors.append(f"{ref.id}/{s.id} 跨集合重复")
            elif SequenceMatcher(None, other, norm, autojunk=False).ratio() >= 0.82:
                similar.append([ref.id, s.id])
        seen[norm] = s
        try:
            base = generate(s.request)
            if not base.blocks or base.status == "clarify":
                raise ValueError("未解决输入")
            if s.rejected and completion(s.request, base, s.target) == completion(
                s.request, base, s.rejected
            ):
                raise ValueError("偏好对的模型输出完全相同")
            for target in [s.target] + ([s.rejected] if s.rejected else []):
                validate(target, s.request.scene)
                if not target.blocks or target.status != "ready":
                    raise ValueError("零监督或目标未完成")
                merged = merge(
                    s.request, base, json.loads(completion(s.request, base, target)[0]["content"])
                )
                if merged.blocks != target.blocks:
                    raise ValueError("无法无损还原目标块")
        except (ValueError, KeyError, TypeError, IndexError) as e:
            errors.append(f"{s.id} {e}")
    return dict(count=len(rows), errors=errors, similar=similar, coverage=dict(coverage))


def dialogs(s):
    base = generate(s.request)
    data = {"prompt": prompt(s.request, base)}
    data["chosen" if s.rejected else "completion"] = completion(s.request, base, s.target)
    if s.rejected:
        data["rejected"] = completion(s.request, base, s.rejected)
    return data


def export(rows, dest, store=None, tokenizer=None, budget=4096, token_identity=None):
    report = audit(rows)
    if report["errors"]:
        raise ValueError(compact(report))
    allowed = {r["id"] for r in store.history(training=True)} if store else set()
    meta, sets, excluded, oversized = [], defaultdict(list), [], []
    for s in rows:
        if (
            not s.split
            or s.deleted
            or not (s.reviewed and s.redacted and s.authorized)
            or (s.source == "history" or s.history_id)
            and s.history_id not in allowed
        ):
            excluded.append(s.id)
            continue
        name = s.split + ("-dpo" if s.rejected else "-sft") + ".jsonl"
        data = dialogs(s)
        if tokenizer is not None:
            try:
                lengths = [
                    len(encode(tokenizer, data["prompt"], data[k])[0])
                    for k in data
                    if k != "prompt"
                ]
            except ValueError as exc:
                raise ValueError(s.id + " " + str(exc)) from exc
            if max(lengths) > budget:
                oversized.append(s.id)
                continue
        sets[name].append(data)
        meta.append(
            dict(
                file=name,
                line=len(sets[name]),
                scene=s.request.scene,
                **(
                    {"request": s.request.model_dump(mode="json", by_alias=True)}
                    if s.split == "validation"
                    else {}
                ),
                **s.model_dump(exclude={"request", "target", "rejected"}),
            )
        )
    if not meta:
        raise ValueError("无可导出样本 " + str(excluded) + " 超长 " + str(oversized))
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    sets["metadata.jsonl"] = meta
    for name, content in sets.items():
        write(dest / name, content)
    manifest = dict(
        count=len(meta),
        excluded=excluded,
        similar=report["similar"],
        oversized=oversized,
        tokenizer=token_identity,
        budget=budget if tokenizer is not None else None,
        histories=sorted({s["history_id"] for s in meta if s["history_id"]}),
        hashes={name: digest(dest / name) for name in sets},
    )
    (dest / "manifest.json").write_text(compact(manifest), encoding="utf8")
    if manifest["histories"]:
        store.register(dest, manifest["histories"])
    return manifest


def verify(dest, store=None):
    dest = Path(dest)
    manifest = json.loads((dest / "manifest.json").read_text("utf8"))
    if (
        (dest / "DISABLED").exists()
        or manifest["histories"]
        and (
            not store
            or not set(manifest["histories"]) <= {r["id"] for r in store.history(training=True)}
        )
    ):
        raise ValueError("快照已停用，请重新构建")
    for name, expected in manifest["hashes"].items():
        if Path(name).name != name or digest(dest / name) != expected:
            raise ValueError("校验失败 " + name)
    return manifest


def inspect(dest, tokenizer, limit, store=None):
    verify(dest, store)
    cache, details = {}, []
    for m in read(dest / "metadata.jsonl"):
        name = m["file"]
        if name not in cache:
            cache[name] = read(dest / name)
        row = cache[name][m["line"] - 1]
        for side in row.keys() - {"prompt"}:
            try:
                ids, labels = encode(tokenizer, row["prompt"], row[side])
            except ValueError as exc:
                raise ValueError(m["id"] + " " + str(exc)) from exc
            active = [i for i in labels if i != -100]
            details.append(
                dict(
                    id=m["id"],
                    scene=m.get("scene"),
                    side=side,
                    length=len(ids),
                    supervised=len(active),
                    over=len(ids) > limit,
                    decoded=tokenizer.decode(active),
                )
            )
    return details
