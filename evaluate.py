import argparse
import csv
import json
from pathlib import Path
import torch
from torch import nn
from config import DATA_DIR, RESULTS_DIR, BATCH_SIZE
from dataset import load_dataset, make_loader
from models import SwinTransformer
from utils import get_device, classification_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=RESULTS_DIR / "swin" / "best_model.pt")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--device", choices=["auto", "mps", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    device = get_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    settings = checkpoint["model_config"]
    classes = checkpoint["classes"]
    dataset = load_dataset(args.data_dir)
    if dataset.categories != classes or len(dataset) != sum(map(len, checkpoint["splits"].values())):
        raise ValueError("Dataset does not match the saved split.")
    loader = make_loader(dataset, checkpoint["splits"]["test"], settings["image_size"], args.batch_size)
    model = SwinTransformer(**settings).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    criterion = nn.CrossEntropyLoss()
    n = len(classes)
    matrix = torch.zeros(n, n, dtype=torch.long)
    total_loss = 0.0
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            total_loss += criterion(logits, labels.to(device)).item() * labels.size(0)
            predictions = logits.argmax(dim=1).cpu()
            matrix += torch.bincount(labels * n + predictions, minlength=n * n).reshape(n, n)
    metrics, precision, recall, f1, support = classification_metrics(matrix)
    metrics["test_loss"] = total_loss / len(loader.dataset)
    metrics["test_samples"] = len(loader.dataset)
    metrics["checkpoint_epoch"] = checkpoint["epoch"]
    metrics["quick_test_checkpoint"] = checkpoint["quick_test"]
    if checkpoint["quick_test"]:
        print("Warning: this checkpoint was trained in quick-test mode.")
    output = args.checkpoint.parent
    with (output / "test_metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)
    with (output / "class_metrics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "precision", "recall", "f1", "support"])
        for i, name in enumerate(classes):
            writer.writerow([name, precision[i].item(), recall[i].item(), f1[i].item(), int(support[i])])
    with (output / "confusion_matrix.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["actual/predicted", *classes])
        for name, row in zip(classes, matrix.tolist()):
            writer.writerow([name, *row])
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
