"""Inkling2GPTModel takes GPTModel's output hook, which --log-probs-backend fused_lm_head runs the output layer
through a tile of rows at a time."""

import inspect

import pytest

# Inkling2's model imports Transformer Engine; the checks themselves run on CPU.
pytest.importorskip("transformer_engine")

from megatron.core.models.gpt.gpt_model import GPTModel  # noqa: E402

from miles_plugins.models.inkling2.model import Inkling2GPTModel  # noqa: E402


def test_the_forward_names_the_hook_the_fused_lm_head_check_reads():
    """check_model_takes_output_processor reads the class's own forward, not GPTModel's behind **kwargs."""
    assert "output_processor" in inspect.signature(Inkling2GPTModel.forward).parameters


@pytest.mark.parametrize("hooked", [False, True], ids=["default", "fused_lm_head"])
def test_the_forward_hands_gptmodel_the_hook_only_when_set(monkeypatch, hooked):
    seen = {}
    monkeypatch.setattr(GPTModel, "forward", lambda self, *args, **kwargs: seen.update(args=args, kwargs=kwargs))
    model = Inkling2GPTModel.__new__(Inkling2GPTModel)  # the forward reads nothing of the module without images
    hook = {"output_processor": object(), "output_processor_context": object()} if hooked else {}
    Inkling2GPTModel.forward(model, "tokens", position_ids="positions", **hook)
    assert seen == {"args": ("tokens",), "kwargs": {"position_ids": "positions", **hook}}
