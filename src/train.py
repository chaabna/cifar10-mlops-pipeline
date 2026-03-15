"""
Training loop with checkpointing, early stopping, TensorBoard + MLflow logging.

Training command:
    python -m src.train --config configs/config.yaml

Environment:
    pip install -r requirements.txt
"""
import argparse
import os
import time

import mlflow
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import yaml

from src.seed import set_seed
from src.dataset import load_cifar10
from src.model import build_model
from src.evaluate import compute_metrics


class EarlyStopping:
    """Stop training when validation metric stops improving."""

    def __init__(self, patience: int = 7, min_delta: float = 0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None

    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False
        if score < self.best_score + self.min_delta:
            self.counter += 1
            return self.counter >= self.patience
        self.best_score = score
        self.counter = 0
        return False


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in tqdm(loader, desc="Training", leave=False):
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    return running_loss / total, correct / total


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_targets = []

    for inputs, targets in tqdm(loader, desc="Validating", leave=False):
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, targets)

        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        all_preds.extend(predicted.cpu().tolist())
        all_targets.extend(targets.cpu().tolist())

    avg_loss = running_loss / len(all_targets)
    metrics = compute_metrics(all_targets, all_preds)
    return avg_loss, metrics


def save_checkpoint(model, optimizer, epoch, val_metrics, path):
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_metrics": val_metrics,
    }, path)


def main():
    parser = argparse.ArgumentParser(description="Train ResNet18 on CIFAR-10")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    # Reproducibility
    set_seed(cfg["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Data
    train_loader, val_loader, test_loader = load_cifar10(
        data_dir=cfg["data"]["data_dir"],
        seed=cfg["seed"],
        batch_size=cfg["data"]["batch_size"],
        num_workers=cfg["data"]["num_workers"],
        val_ratio=cfg["data"]["val_split"],
    )
    print(f"Train: {len(train_loader.dataset)} | Val: {len(val_loader.dataset)} | Test: {len(test_loader.dataset)}")

    # Model
    model = build_model(
        num_classes=cfg["model"]["num_classes"],
        dropout=cfg["model"]["dropout"],
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    # Loss, optimizer, scheduler
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg["training"]["T_max"])
    early_stopping = EarlyStopping(patience=cfg["training"]["early_stopping_patience"])

    # Logging
    writer = SummaryWriter(cfg["logging"]["tensorboard_dir"])
    mlflow.set_tracking_uri(cfg["logging"]["mlflow_tracking_uri"])
    mlflow.set_experiment(cfg["logging"]["experiment_name"])

    os.makedirs("checkpoints", exist_ok=True)

    best_f1 = 0.0

    with mlflow.start_run():
        mlflow.log_params({
            "seed": cfg["seed"],
            "model": cfg["model"]["name"],
            "batch_size": cfg["data"]["batch_size"],
            "lr": cfg["training"]["learning_rate"],
            "weight_decay": cfg["training"]["weight_decay"],
            "optimizer": cfg["training"]["optimizer"],
            "dropout": cfg["model"]["dropout"],
            "epochs": cfg["training"]["epochs"],
        })

        for epoch in range(1, cfg["training"]["epochs"] + 1):
            start_time = time.time()

            train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_metrics = validate(model, val_loader, criterion, device)
            scheduler.step()

            epoch_time = time.time() - start_time

            # TensorBoard logging
            writer.add_scalar("Loss/train", train_loss, epoch)
            writer.add_scalar("Loss/val", val_loss, epoch)
            writer.add_scalar("Accuracy/train", train_acc, epoch)
            writer.add_scalar("Accuracy/val", val_metrics["accuracy"], epoch)
            writer.add_scalar("F1/val", val_metrics["f1_macro"], epoch)
            writer.add_scalar("LR", optimizer.param_groups[0]["lr"], epoch)

            # MLflow logging
            mlflow.log_metrics({
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_acc": train_acc,
                "val_acc": val_metrics["accuracy"],
                "val_f1_macro": val_metrics["f1_macro"],
                "lr": optimizer.param_groups[0]["lr"],
            }, step=epoch)

            print(
                f"Epoch {epoch:3d}/{cfg['training']['epochs']} | "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_metrics['accuracy']:.4f} | "
                f"Val F1: {val_metrics['f1_macro']:.4f} | "
                f"Time: {epoch_time:.1f}s"
            )

            # Save best checkpoint
            if val_metrics["f1_macro"] > best_f1:
                best_f1 = val_metrics["f1_macro"]
                ckpt_path = f"checkpoints/best_resnet18_epoch{epoch}.pt"
                save_checkpoint(model, optimizer, epoch, val_metrics, ckpt_path)
                print(f"  -> Saved best checkpoint: {ckpt_path} (F1={best_f1:.4f})")

            # Early stopping
            if early_stopping(val_metrics["f1_macro"]):
                print(f"Early stopping triggered at epoch {epoch}")
                break

        # Final test evaluation
        print("\n--- Final Test Evaluation ---")
        test_loss, test_metrics = validate(model, test_loader, criterion, device)
        mlflow.log_metrics({
            "test_loss": test_loss,
            "test_acc": test_metrics["accuracy"],
            "test_f1_macro": test_metrics["f1_macro"],
        })
        print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_metrics['accuracy']:.4f} | "
              f"Test F1: {test_metrics['f1_macro']:.4f}")

    writer.close()
    print("Training complete.")


if __name__ == "__main__":
    main()
