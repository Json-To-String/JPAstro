"""Train a binary Perseus membership classifier with uv run src/train.py."""

import argparse
import json
import random
from datetime import datetime
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from splits import grouped_folds

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "Images" / "PCC-and-SpecSearch"


def split_catalog(seed):
    return next(grouped_folds(ROOT / "Sheets/trainObjects_filtered.csv", seed))


class Galaxies(Dataset):
    def __init__(self, samples, training):
        self.samples = samples
        steps = [transforms.Resize((224, 224))]
        if training:
            steps.append(transforms.RandomRotation(180, transforms.InterpolationMode.BILINEAR))
        self.transform = transforms.Compose([
            *steps,
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        name, label = self.samples[index]
        with Image.open(IMAGES / name) as image:
            return self.transform(image.convert("RGB")), label


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = correct = 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = nn.functional.cross_entropy(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(labels)
            correct += (logits.argmax(1) == labels).sum().item()
    return total_loss / len(loader.dataset), correct / len(loader.dataset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pretrained", action="store_true", help="Fine-tune ImageNet weights (downloads once)")
    parser.add_argument("--smoke", action="store_true", help="Run one batch per split without saving")
    parser.add_argument("--output", type=Path, help="Also export the best checkpoint to a new file")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.lr) <= 0:
        parser.error("epochs, batch size and learning rate must be positive")

    train, val = split_catalog(args.seed)
    if args.smoke:
        fit(args, train, val)
    else:
        from torch.utils.tensorboard import SummaryWriter
        export = args.output
        if export and export.exists():
            parser.error(f"{export} already exists. Choose a new path or omit --output.")
        init = "imagenet" if args.pretrained else "random"
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        run = ROOT / "results/runs" / f"{stamp}-{init}-lr{args.lr}-bs{args.batch_size}"
        run.mkdir(parents=True)
        print(f"Run directory {run}", flush=True)
        args.output = run / "best.pt"
        with SummaryWriter(str(run)) as writer:
            fit(args, train, val, writer)
        if export:
            import shutil
            export.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("rb") as source, export.open("xb") as dest:
                shutil.copyfileobj(source, dest)
            print(f"Exported {export}")


def fit(args, train, val, writer=None, fixed_epochs=False):
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and torch.backends.mps.is_available():
        device = "mps"
    if args.smoke:
        random.Random(args.seed).shuffle(train)
        train, val = train[:args.batch_size], val[:args.batch_size]
        args.epochs = 1
    print(f"Device {device} | train {len(train)} | validation {len(val)}", flush=True)
    train_loader = DataLoader(Galaxies(train, True), args.batch_size, shuffle=True)
    val_loader = DataLoader(Galaxies(val, False), args.batch_size)

    weights = models.ResNet50_Weights.DEFAULT if args.pretrained else None
    model = models.resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.to(device)
    torch.manual_seed(args.seed)  # Match augmentation and shuffle order across initializations.
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        loss, acc = run_epoch(model, train_loader, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, device)
        print(f"Epoch {epoch}/{args.epochs} | train loss {loss:.4f} acc {acc:.1%} | "
              f"validation loss {val_loss:.4f} acc {val_acc:.1%}", flush=True)
        if writer:
            for name, value in (("loss/train", loss), ("loss/validation", val_loss),
                                ("accuracy/train", acc), ("accuracy/validation", val_acc)):
                writer.add_scalar(name, value, epoch)
        if not args.smoke and not fixed_epochs and val_loss < best:
            best = val_loss
            args.output.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model_state_dict": model.state_dict(),
                "classes": ["background", "member"],
                "epoch": epoch,
                "val_loss": best,
                "seed": args.seed,
                "pretrained": args.pretrained,
                "lr": args.lr, "batch_size": args.batch_size,
                "validation_files": [name for name, _ in val],
            }, args.output)
            summary = dict(pretrained=args.pretrained, seed=args.seed, lr=args.lr,
                           batch_size=args.batch_size, epochs=args.epochs,
                           best_epoch=epoch, val_loss=best, val_accuracy=val_acc)
            args.output.with_name("best.json").write_text(json.dumps(summary, indent=2) + "\n")
            print(f"Saved {args.output}", flush=True)

    return model


if __name__ == "__main__":
    main()
