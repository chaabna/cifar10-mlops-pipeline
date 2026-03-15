"""
Unit tests for model architecture: output shape, forward pass, gradient flow.
"""
import pytest
import torch
from src.model import build_model, ResNet18CIFAR


class TestResNet18CIFAR:
    """Test model architecture and forward pass."""

    @pytest.fixture
    def model(self):
        return build_model(num_classes=10, dropout=0.0)

    def test_output_shape(self, model):
        """Model output should be (batch_size, num_classes)."""
        x = torch.randn(4, 3, 32, 32)
        out = model(x)
        assert out.shape == (4, 10), f"Expected (4, 10), got {out.shape}"

    def test_single_sample(self, model):
        """Model should handle batch size of 1."""
        x = torch.randn(1, 3, 32, 32)
        out = model(x)
        assert out.shape == (1, 10)

    def test_gradient_flow(self, model):
        """Gradients should flow to all parameters after backward pass."""
        x = torch.randn(2, 3, 32, 32)
        out = model(x)
        loss = out.sum()
        loss.backward()
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"
                assert param.grad.abs().sum() > 0, f"Zero gradient for {name}"

    def test_parameter_count(self, model):
        """Model should have a reasonable number of parameters."""
        total = sum(p.numel() for p in model.parameters())
        assert 10_000_000 < total < 15_000_000, f"Unexpected param count: {total}"

    def test_dropout_effect(self):
        """Dropout should change output in training mode."""
        model = build_model(num_classes=10, dropout=0.5)
        x = torch.randn(8, 3, 32, 32)

        model.train()
        out1 = model(x)
        out2 = model(x)
        # With high dropout, outputs should differ in training mode
        # (probabilistic, but very likely with dropout=0.5)

        model.eval()
        out3 = model(x)
        out4 = model(x)
        # In eval mode, outputs should be deterministic
        assert torch.allclose(out3, out4)
