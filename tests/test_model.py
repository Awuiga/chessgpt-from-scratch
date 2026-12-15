import pytest
import torch
import torch.nn.functional as F

from src.data import load_config
from src.model import ChessGPT

@pytest.fixture
def model():
    config = load_config()
    return ChessGPT(config)


def test_output_shape(model):
    input_ids = torch.randint(0, 1970, (2, 128))
    logits = model(input_ids)

    assert logits.shape == (2, 128, 1970)


def test_finite_logits(model):
    input_ids = torch.randint(0, 1970, (2, 128))
    logits = model(input_ids)

    assert torch.isfinite(logits).all()


def test_weight_tying(model):
    assert model.lm_head.weight is model.token_embedding.weight


def test_backward(model):
    input_ids = torch.randint(0, 1970, (2, 128))
    targets = torch.randint(0, 1970, (2, 128))

    logits = model(input_ids)
    loss = F.cross_entropy(
        logits.reshape(-1, 1970),
        targets.reshape(-1)
    )

    loss.backward()

    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()

def test_causal_masking(model):
    model.eval()

    input_ids = torch.randint(0, 1970, (2, 128))
    modified_ids = input_ids.clone()
    modified_ids[:, 64:] = torch.randint(0, 1970, (2, 64))

    with torch.no_grad():
        logits = model(input_ids)
        modified_logits = model(modified_ids)

    assert torch.allclose(
        logits[:, :64],
        modified_logits[:, :64],
        atol=1e-5,
        rtol=1e-5
    )

def test_eval_determinism(model):
    model.eval()

    input_ids = torch.randint(0, 1970, (2, 128))

    with torch.no_grad():
        logits1 = model(input_ids)
        logits2 = model(input_ids)

    assert torch.allclose(logits1, logits2)

def test_context_limit(model):
    input_ids = torch.randint(0, 1970, (2, 129))

    with pytest.raises(ValueError):
        model(input_ids)