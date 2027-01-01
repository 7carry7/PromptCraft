from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from expand import make, PPT, AD
from review_expanded import apply
from promptcraft.data.pipeline import audit, dialogs


def test_synthetic_layouts():
    topics = [topic for pool in (PPT, AD) for group in pool for topic in group.split()]
    assert len(set(topics)) == len(topics) == 178
    for scene, pool in [("ppt", PPT), ("ad_video", AD)]:
        assert [len(x.split()) for x in pool] == [55, 14, 20]
        rows = [make(scene, x, i, "train") for i, x in enumerate(pool[0].split()[:10])]
        assert not audit(rows)["errors"]
        last = rows[-1]
        assert last.request.action == "revise"
        assert last.request.previous.blocks[0] == last.target.blocks[0]
        assert "previous" in dialogs(last)["prompt"][1]["content"]


def test_votes_need_explicit_choice():
    assert [r["vote"] for r in apply([{} for _ in range(4)], ["ra", "le", "t", "x"])] == [
        "right",
        "left",
        "tie",
        "neither",
    ]
    with pytest.raises(ValueError):
        apply([{}], [])
    with pytest.raises(ValueError):
        apply([{}], ["auto"])
