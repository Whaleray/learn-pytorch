"""Single-image CIFAR-10 inference CLI (prints Top-3 class probabilities)."""

import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from model import CIFAR10_CLASSES, CIFAR10_MEAN, CIFAR10_STD, Cifar10CNN, Tudui

ROOT = Path(__file__).resolve().parent


def load_model(weights_path: Path, mode: str, device: torch.device):
    try:
        checkpoint = torch.load(weights_path, map_location=device, weights_only=True)
    except Exception:
        # shortcut: legacy baseline checkpoints may store full pickled nn.Module; remove fallback once re-exported as state_dict.
        checkpoint = torch.load(weights_path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        detected_mode = checkpoint.get("mode", mode)
        net = Cifar10CNN() if detected_mode == "enhanced" else Tudui()
        net.load_state_dict(checkpoint["state_dict"])
        return net.to(device).eval(), detected_mode
    return checkpoint.to(device).eval(), "baseline"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="Path to input image")
    parser.add_argument(
        "--weights",
        type=Path,
        default=ROOT / "checkpoints" / "cifar10_enhanced_best.pth",
        help="Path to saved model checkpoint",
    )
    parser.add_argument("--model", choices=("enhanced", "baseline"), default="enhanced")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, mode = load_model(args.weights, args.model, device)

    tf_steps = [transforms.Resize((32, 32)), transforms.ToTensor()]
    if mode == "enhanced":
        tf_steps.append(transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD))
    transform = transforms.Compose(tf_steps)

    image = Image.open(args.image).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0]
        top_probs, top_indices = torch.topk(probs, k=3)

    print(f"Image: {args.image} | Model: {mode} | Device: {device}")
    for rank, (prob, idx) in enumerate(zip(top_probs.tolist(), top_indices.tolist()), 1):
        print(f"  Top-{rank}: {CIFAR10_CLASSES[idx]:<12} ({prob * 100:.2f}%)")


if __name__ == "__main__":
    main()
