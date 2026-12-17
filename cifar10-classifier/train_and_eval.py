"""End-to-end CIFAR-10 training, evaluation, and baseline-vs-enhanced benchmark."""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision
from torch import nn, optim

from model import (
    CIFAR10_CLASSES,
    CIFAR10_MEAN,
    CIFAR10_STD,
    Cifar10CNN,
    Tudui,
    count_parameters,
)

ROOT = Path(__file__).resolve().parent


def load_cifar10_tensors(data_dir: Path, enhanced: bool, device: torch.device):
    """Load CIFAR-10 directly into memory tensors to eliminate per-image PIL overhead."""
    train_set = torchvision.datasets.CIFAR10(str(data_dir), train=True, download=True)
    test_set = torchvision.datasets.CIFAR10(str(data_dir), train=False, download=True)

    x_train = torch.from_numpy(train_set.data).permute(0, 3, 1, 2).float().div_(255.0)
    y_train = torch.tensor(train_set.targets, dtype=torch.long)
    x_test = torch.from_numpy(test_set.data).permute(0, 3, 1, 2).float().div_(255.0)
    y_test = torch.tensor(test_set.targets, dtype=torch.long)

    if enhanced:
        mean = torch.tensor(CIFAR10_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(CIFAR10_STD, dtype=torch.float32).view(1, 3, 1, 1)
        x_train = (x_train - mean) / std
        x_test = (x_test - mean) / std

    return (
        x_train.to(device),
        y_train.to(device),
        x_test.to(device),
        y_test.to(device),
    )


def augment_batch(imgs: torch.Tensor) -> torch.Tensor:
    """Fast GPU/CPU batch RandomCrop(32, padding=4) + RandomHorizontalFlip."""
    n, _, h, w = imgs.shape
    padded = F.pad(imgs, (4, 4, 4, 4), mode="reflect")
    dy = torch.randint(0, 9, (n,), device=imgs.device)
    dx = torch.randint(0, 9, (n,), device=imgs.device)
    ys = dy[:, None, None] + torch.arange(h, device=imgs.device)[None, :, None]
    xs = dx[:, None, None] + torch.arange(w, device=imgs.device)[None, None, :]
    batch_idx = torch.arange(n, device=imgs.device)[:, None, None]
    cropped = padded[batch_idx, :, ys, xs].permute(0, 3, 1, 2)

    flip_mask = torch.rand(n, device=imgs.device) < 0.5
    if flip_mask.any():
        cropped[flip_mask] = torch.flip(cropped[flip_mask], dims=[3])
    return cropped


def evaluate(model: nn.Module, x_test: torch.Tensor, y_test: torch.Tensor, batch_size: int, loss_fn: nn.Module):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = y_test.size(0)
    confusion = [[0] * 10 for _ in range(10)]
    all_preds = []
    all_probs = []
    with torch.no_grad():
        for start in range(0, total, batch_size):
            imgs = x_test[start:start + batch_size]
            targets = y_test[start:start + batch_size]
            logits = model(imgs)
            loss = loss_fn(logits, targets)
            probs = torch.softmax(logits, dim=1)
            conf, preds = probs.max(dim=1)

            total_loss += loss.item() * targets.size(0)
            correct += (preds == targets).sum().item()
            for t, p in zip(targets.cpu().tolist(), preds.cpu().tolist()):
                confusion[t][p] += 1
            all_preds.extend(preds.cpu().tolist())
            all_probs.extend(conf.cpu().tolist())

    return total_loss / total, correct / total, confusion, all_preds, all_probs


def run_experiment(mode: str, data_dir: Path, epochs: int, batch_size: int, device: torch.device, ckpt_dir: Path):
    torch.manual_seed(42)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(42)

    enhanced = mode == "enhanced"
    x_train, y_train, x_test, y_test = load_cifar10_tensors(data_dir, enhanced=enhanced, device=device)
    model = Cifar10CNN().to(device) if enhanced else Tudui().to(device)
    loss_fn = nn.CrossEntropyLoss()

    if enhanced:
        optimizer = optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    else:
        optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        scheduler = None

    history = {"train_loss": [], "test_loss": [], "test_acc": []}
    best_acc = 0.0
    best_confusion = None
    best_preds = None
    best_probs = None
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"cifar10_{mode}_best.pth"

    n_train = y_train.size(0)
    t0 = time.perf_counter()
    print(f"\n=== Running [{mode}] ({count_parameters(model):,} params) on {device} for {epochs} epochs ===", flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        running_loss = 0.0
        for start in range(0, n_train, batch_size):
            idx = perm[start:start + batch_size]
            imgs = x_train[idx]
            if enhanced:
                imgs = augment_batch(imgs)
            targets = y_train[idx]

            optimizer.zero_grad(set_to_none=True)
            logits = model(imgs)
            loss = loss_fn(logits, targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * targets.size(0)
        if scheduler is not None:
            scheduler.step()

        train_loss = running_loss / n_train
        test_loss, test_acc, confusion, preds, probs = evaluate(model, x_test, y_test, batch_size, loss_fn)
        history["train_loss"].append(round(train_loss, 5))
        history["test_loss"].append(round(test_loss, 5))
        history["test_acc"].append(round(test_acc, 5))

        if test_acc >= best_acc:
            best_acc = test_acc
            best_confusion = confusion
            best_preds = preds
            best_probs = probs
            torch.save(
                {"mode": mode, "state_dict": model.state_dict(), "test_acc": best_acc},
                ckpt_path,
            )

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:02d}/{epochs} | train_loss={train_loss:.4f} | "
                f"test_loss={test_loss:.4f} | test_acc={test_acc * 100:.2f}%",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    print(f"[{mode}] Best test_acc={best_acc * 100:.2f}% in {elapsed:.1f}s -> saved {ckpt_path}", flush=True)

    return {
        "mode": mode,
        "params": count_parameters(model),
        "epochs": epochs,
        "elapsed_sec": round(elapsed, 2),
        "best_test_acc": round(best_acc, 5),
        "history": history,
        "confusion_matrix": best_confusion,
        "sample_preds": best_preds[:24],
        "sample_probs": [round(p, 4) for p in best_probs[:24]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("baseline", "enhanced", "both"), default="enhanced")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--ckpt-dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--save-metrics", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Device: {device} ({device_name}) | PyTorch {torch.__version__}", flush=True)

    modes = ("baseline", "enhanced") if args.model == "both" else (args.model,)
    results = {
        "device": device_name,
        "torch_version": torch.__version__,
        "classes": list(CIFAR10_CLASSES),
        "runs": {},
    }
    for mode in modes:
        results["runs"][mode] = run_experiment(
            mode, args.data_dir, args.epochs, args.batch_size, device, args.ckpt_dir
        )

    if args.save_metrics is not None:
        args.save_metrics.parent.mkdir(parents=True, exist_ok=True)
        args.save_metrics.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Metrics saved to {args.save_metrics}", flush=True)


if __name__ == "__main__":
    main()
