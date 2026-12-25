import argparse
import csv
import json
import time
from pathlib import Path
import torch
from torch import nn
from config import (DATA_DIR, RESULTS_DIR, BATCH_SIZE, EPOCHS,
                    LEARNING_RATE, WEIGHT_DECAY, SEED, NUM_WORKERS, model_config)
from dataset import load_dataset, stratified_split, make_loader
from models import SwinTransformer
from utils import set_seed, get_device, count_parameters, run_epoch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "swin")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--device", choices=["auto", "mps", "cpu", "cuda"], default="auto")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--no-shift", action="store_true")
    parser.add_argument("--max-batches", type=int, default=None)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or (args.max_batches is not None and args.max_batches < 1):
        parser.error("epochs, batch-size and max-batches must be positive")
    set_seed(args.seed)
    device = get_device(args.device)
    print("Device:", device, flush=True)
    if args.max_batches is not None:
        print("Quick test only: metrics are not full-dataset results.", flush=True)
    dataset = load_dataset(args.data_dir, args.download)
    splits = stratified_split(dataset.y, args.seed)
    classes = dataset.categories
    settings = model_config(len(classes), not args.no_shift)
    train_loader = make_loader(dataset, splits["train"], settings["image_size"],
                               args.batch_size, train=True, workers=args.workers)
    val_loader = make_loader(dataset, splits["val"], settings["image_size"],
                             args.batch_size, workers=args.workers)
    model = SwinTransformer(**settings).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    args.output.mkdir(parents=True, exist_ok=True)
    print("Classes:", len(classes), flush=True)
    print("Split sizes:", {k: len(v) for k, v in splits.items()}, flush=True)
    print("Parameters:", count_parameters(model), flush=True)
    history_path = args.output / "history.csv"
    with (args.output / "splits.json").open("w") as f:
        json.dump({"classes": classes, "indices": splits, "seed": args.seed}, f)
    with (args.output / "config.json").open("w") as f:
        json.dump({"model": settings, "epochs": args.epochs, "batch_size": args.batch_size,
                   "lr": args.lr, "weight_decay": WEIGHT_DECAY, "seed": args.seed,
                   "device": str(device), "max_batches": args.max_batches}, f, indent=2)
    best_accuracy = -1.0
    with history_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "lr", "seconds"])
        for epoch in range(1, args.epochs + 1):
            start = time.perf_counter()
            lr = optimizer.param_groups[0]["lr"]
            train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer, args.max_batches)
            val_loss, val_acc = run_epoch(model, val_loader, criterion, device, max_batches=args.max_batches)
            seconds = time.perf_counter() - start
            writer.writerow([epoch, train_loss, train_acc, val_loss, val_acc, lr, seconds])
            f.flush()
            print(f"Epoch {epoch}/{args.epochs} | train loss {train_loss:.4f} | train acc {train_acc:.2%} | val loss {val_loss:.4f} | val acc {val_acc:.2%} | {seconds:.1f}s", flush=True)
            if val_acc > best_accuracy:
                best_accuracy = val_acc
                torch.save({"model_state": model.state_dict(), "model_config": settings,
                            "classes": classes, "splits": splits, "seed": args.seed,
                            "epoch": epoch, "val_accuracy": val_acc,
                            "quick_test": args.max_batches is not None}, args.output / "best_model.pt")
            scheduler.step()
    print("Best validation accuracy:", f"{best_accuracy:.2%}")
    print("Saved:", args.output / "best_model.pt")


if __name__ == "__main__":
    main()
