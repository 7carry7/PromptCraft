"""基础检查仅依赖标准库。"""
import importlib.metadata as meta
import platform
import shutil
import subprocess
import sys
import tempfile

from .paths import LOCAL


def gpu_info():
    info = {"cuda": False, "arch_list": None, "bf16": None}
    try:
        info["nvidia_smi"] = subprocess.check_output([
            "nvidia-smi", "--query-gpu=name,driver_version,compute_cap,memory.free,memory.total",
            "--format=csv"], text=True, timeout=10, stderr=subprocess.STDOUT).strip()
    except (OSError, subprocess.SubprocessError):
        info["nvidia_smi"] = "无法检测 NVIDIA 设备"
    try:
        import torch
        info.update(torch=torch.__version__, cuda=torch.cuda.is_available(),
                    runtime=torch.version.cuda)
        if info["cuda"]:
            info.update(device=torch.cuda.get_device_name(), arch_list=torch.cuda.get_arch_list(),
                        bf16=torch.cuda.is_bf16_supported(),
                        free_mib=torch.cuda.mem_get_info()[0] // 2**20)
    except (ImportError, OSError, RuntimeError) as exc:
        info["torch_check"] = f"未验证 GPU 推理与训练（{type(exc).__name__}）"
    return info


def check(gpu=False):
    report = {"python": platform.python_version(), "platform": platform.platform(),
              "python_ok": sys.version_info >= (3, 11), "packages": {}, "writable": {}}
    for pkg in ("gradio", "pydantic", "PyYAML", "pytest"):
        try:
            report["packages"][pkg] = meta.version(pkg)
        except meta.PackageNotFoundError:
            report["packages"][pkg] = None
    for name in ("hf", "tmp", "runs"):
        path = LOCAL / name
        try:
            path.mkdir(exist_ok=True, parents=True)
            with tempfile.TemporaryFile(dir=path):
                report["writable"][name] = True
            report["free_gib"] = round(shutil.disk_usage(path).free / 2**30, 1)
        except OSError:
            report["writable"][name] = False
    if gpu:
        report["gpu"] = gpu_info()
    report["ok"] = (report["python_ok"] and all(report["writable"].values())
                    and all(report["packages"][p] for p in ("gradio", "pydantic", "PyYAML")))
    report["features"] = ("B1 离线生成、局部编辑、网页与导出可用，无需 GPU 或模型"
                          if report["ok"] else "请检查 Python、基础依赖与 local 目录权限")
    return report
