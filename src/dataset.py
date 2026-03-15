"""
CIFAR-10 dataset loading, preprocessing, and splitting.

Dataset: CIFAR-10
- Size: 60,000 32x32 color images (50k train + 10k test)
- Source: https://www.cs.toronto.edu/~kriz/cifar.html (Krizhevsky, 2009)
- Classes: 10 (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck)
- Split strategy: 80% train / 10% val / 10% test (stratified)
- Cleaning: normalized to ImageNet statistics, augmented with random crops and flips
"""
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split

from src.seed import worker_init_fn


CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

IMAGENET_MEAN = (0.4914, 0.4822, 0.4465)
IMAGENET_STD = (0.2470, 0.2435, 0.2616)


def get_transforms(train: bool = True) -> transforms.Compose:
    """Get data transforms with augmentation for training."""
    if train:
        return transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def load_cifar10(data_dir: str = "./data", seed: int = 42, batch_size: int = 128,
                 num_workers: int = 2, val_ratio: float = 0.1):
    """Load CIFAR-10 with stratified train/val/test splits.

    Returns:
        train_loader, val_loader, test_loader
    """
    full_train = datasets.CIFAR10(
        root=data_dir, train=True, download=True,
        transform=get_transforms(train=True)
    )
    test_dataset = datasets.CIFAR10(
        root=data_dir, train=False, download=True,
        transform=get_transforms(train=False)
    )

    # Stratified split: train -> train + val
    targets = full_train.targets
    train_idx, val_idx = train_test_split(
        range(len(full_train)),
        test_size=val_ratio,
        stratify=targets,
        random_state=seed,
    )

    train_subset = Subset(full_train, train_idx)

    # Val subset uses eval transforms (no augmentation)
    val_base = datasets.CIFAR10(
        root=data_dir, train=True, download=False,
        transform=get_transforms(train=False)
    )
    val_subset = Subset(val_base, val_idx)

    loader_kwargs = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=worker_init_fn,
    )

    train_loader = DataLoader(train_subset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_subset, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)

    return train_loader, val_loader, test_loader
