import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import RESULTS_DIR


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=Path, default=RESULTS_DIR / "swin" / "history.csv")
    args = parser.parse_args()
    with args.history.open() as f:
        rows = list(csv.DictReader(f))
    epochs = [int(r["epoch"]) for r in rows]
    for metric in ("loss", "accuracy"):
        fig, ax = plt.subplots()
        for split in ("train", "val"):
            values = [float(r[f"{split}_{metric}"]) for r in rows]
            ax.plot(epochs, values, marker="o", label=split)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(metric.capitalize())
        ax.set_title(f"Training and validation {metric}")
        ax.legend()
        ax.grid(alpha=0.2)
        fig.tight_layout()
        path = args.history.parent / f"{metric}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print("Saved:", path)


if __name__ == "__main__":
    main()
