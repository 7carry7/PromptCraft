"""Explicit download only. Verify every file against the pinned Qwen inventory."""

import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--base", choices=["qwen4", "qwen17"], default="qwen4")
key = parser.parse_args().base
repo = {"qwen4": "Qwen3-4B-Instruct-2507", "qwen17": "Qwen3-1.7B"}[key]
root = Path("local/hf") / key
root.mkdir(parents=True, exist_ok=True)
inventory = json.loads(Path(f"locks/{key}.json").read_text("utf-8-sig"))


def fetch(row):
    name = row["Name"]
    path = root / name
    if path.exists() and hashlib.file_digest(path.open("rb"), "sha256").hexdigest() == row["Sha256"]:
        return
    url = f"https://www.modelscope.cn/models/Qwen/{repo}/resolve/master/{name}"
    tmp = path.with_suffix(path.suffix + ".part")
    subprocess.run(
        [
            "curl.exe",
            "--fail",
            "-sSL",
            "--retry",
            "4",
            "--connect-timeout",
            "20",
            "--speed-limit",
            "1024",
            "--speed-time",
            "60",
            "-C",
            "-",
            "-o",
            str(tmp),
            url,
        ],
        check=True,
    )
    with tmp.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != row["Sha256"]:
            raise ValueError(name)
    tmp.replace(path)
    print(name, flush=True)


with concurrent.futures.ThreadPoolExecutor(5) as pool:
    list(pool.map(fetch, sorted(inventory, key=lambda r: r["Size"])))
