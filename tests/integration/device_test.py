import pytest
import torch

from pysentimiento import create_analyzer

# Small model to keep the device tests fast (avoids a large model download).
TINY_MODEL = "hf-internal-testing/tiny-random-DistilBertForSequenceClassification"


@pytest.fixture(scope="module")
def cpu_analyzer():
    return create_analyzer(
        model_name=TINY_MODEL, task="sentiment", lang="en", device="cpu"
    )


def test_device_cpu_places_model_on_cpu(cpu_analyzer):
    assert next(cpu_analyzer.model.parameters()).device.type == "cpu"
    assert cpu_analyzer.device == torch.device("cpu")


def test_device_cpu_predicts_single_and_batch(cpu_analyzer):
    assert cpu_analyzer.predict("a single sentence") is not None
    assert len(cpu_analyzer.predict(["one", "two"])) == 2


def test_default_device_is_unchanged():
    # device=None must preserve the previous automatic-device selection.
    analyzer = create_analyzer(model_name=TINY_MODEL, task="sentiment", lang="en")
    assert analyzer.device == analyzer.eval_trainer.args.device


@pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS device not available"
)
def test_device_mps_places_model_on_mps():
    analyzer = create_analyzer(
        model_name=TINY_MODEL, task="sentiment", lang="en", device="mps"
    )
    assert next(analyzer.model.parameters()).device.type == "mps"
    assert analyzer.predict("a sentence") is not None
