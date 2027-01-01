from argparse import Namespace
import pytest
from promptcraft.training.runner import dpo_settings


def test_dpo_defaults_and_overrides():
    assert dpo_settings(Namespace(stage="dpo")) == dict(lr=5e-6, beta=0.1, epochs=1)
    assert dpo_settings(Namespace(stage="dpo", dpo_beta=0.2, dpo_epochs=2, dpo_lr=2e-5)) == dict(
        lr=2e-5, beta=0.2, epochs=2
    )


@pytest.mark.parametrize(
    "key,value",
    [
        ("lr", 0),
        ("lr", float("inf")),
        ("beta", -1),
        ("beta", float("nan")),
        ("epochs", 1.5),
        ("epochs", 0),
    ],
)
def test_invalid_dpo(key, value):
    with pytest.raises(ValueError):
        dpo_settings(Namespace(stage="dpo", **{"dpo_" + key: value}))
    with pytest.raises(ValueError):
        dpo_settings(Namespace(stage="sft", **{"dpo_" + key: 1}))
