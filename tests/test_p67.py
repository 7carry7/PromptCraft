"""P6.7 protocol tests run without checkpoints, snapshots or a GPU."""

from pathlib import Path
import pytest


@pytest.fixture(scope="module")
def experiment():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
        import p67_eval

        yield p67_eval


def test_validation_direction(experiment):
    from p66_data import dataset, dialogs
    import p66_data
    from unittest.mock import patch

    n = 0
    with patch.object(p66_data, "read", return_value=[]):
        validation = [r for r in dataset() if r.split == "validation"]
    for row in validation:
        d = experiment.body.project(dialogs(row))
        assert experiment.cue(row, d["chosen"][0]["content"])
        assert not experiment.cue(row, d["rejected"][0]["content"])
        n += 1
    assert n == 20


def test_template_pairs(experiment):
    from p67_data import vary, specs, words, generate, Sample
    from p66_data import Request, dialogs

    for scene, tasks in specs.items():
        for i in range(25):
            axis, stem, _, pair, *_ = tasks[i % 5]
            for side in (0, 1):
                req = Request(scene=scene, brief=words[scene].split()[i] + stem + pair[side])
                r = Sample(
                    id=f"cf-{scene}-{i}-{side}",
                    group_id=f"cf-{scene}-{i}",
                    request=req,
                    target=generate(req),
                    source="synthetic",
                    reason="test",
                    tags=["create", axis],
                )
                v = vary(r)
                assert v.request == r.request and v.group_id == r.group_id
                if i // 5 % 3:
                    assert experiment.cue(
                        v, experiment.body.project(dialogs(v))["completion"][0]["content"]
                    )
                else:
                    assert v is r


def test_quality(experiment):
    assert experiment.echo(
        dict(brief="单镜头，红色桌面", raw='{"output":{"s1":"单镜头。","s2":"红色桌面"}}')
    )
    assert not experiment.echo(dict(brief="单镜头", raw='{"s1":"单镜头俯拍"}'))
    assert experiment.repetition('{"p1":"核对资料核对资料核对资料"}') >= 0.2
    assert experiment.rank(dict(total=34, echo=0, looping=0, repeat4=0.07)) < experiment.rank(
        dict(total=34, echo=1, looping=0, repeat4=0.02)
    )
