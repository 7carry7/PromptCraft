"""公开报告不得包含本地诊断详情。"""
import json
from pathlib import Path


def test_public_reports_exclude_device_details():
    private = {"hardware", "device", "nvidia_smi", "arch_list", "free_mib",
               "free_gib", "hostname", "driver_version", "compute_cap"}

    for path in (Path(__file__).resolve().parents[1] / "docs").rglob("*.json"):
        def check_fields(fields):
            assert not private.intersection(fields), path.name
            if "platform" in fields:
                assert fields["platform"] in {"Windows", "Linux", "macOS"}, path.name
            return fields

        json.loads(path.read_text(encoding="utf-8-sig"), object_hook=check_fields)
