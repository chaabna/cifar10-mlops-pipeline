"""
Unit tests for data pipeline: shape validation, normalization, and split integrity.
"""
import pytest
import torch
from src.dataset import get_transforms, CIFAR10_CLASSES


class TestDataTransforms:
    """Test data preprocessing transforms."""

    def test_train_transform_output_shape(self):
        """Verify training transform produces correct tensor shape."""
        transform = get_transforms(train=True)
        # Simulate a PIL image as a 32x32x3 tensor
        dummy = torch.randint(0, 256, (32, 32, 3), dtype=torch.uint8)
        from PIL import Image
        img = Image.fromarray(dummy.numpy())
        result = transform(img)
        assert result.shape == (3, 32, 32), f"Expected (3, 32, 32), got {result.shape}"

    def test_eval_transform_output_shape(self):
        """Verify eval transform produces correct tensor shape."""
        transform = get_transforms(train=False)
        dummy = torch.randint(0, 256, (32, 32, 3), dtype=torch.uint8)
        from PIL import Image
        img = Image.fromarray(dummy.numpy())
        result = transform(img)
        assert result.shape == (3, 32, 32)

    def test_normalization_range(self):
        """Check that normalized values are in a reasonable range."""
        transform = get_transforms(train=False)
        dummy = torch.randint(0, 256, (32, 32, 3), dtype=torch.uint8)
        from PIL import Image
        img = Image.fromarray(dummy.numpy())
        result = transform(img)
        # After normalization, values should be roughly in [-3, 3]
        assert result.min() > -5.0 and result.max() < 5.0

    def test_class_count(self):
        """Verify CIFAR-10 has exactly 10 classes."""
        assert len(CIFAR10_CLASSES) == 10
