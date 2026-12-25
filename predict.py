import argparse
from pathlib import Path
import torch
from PIL import Image
from config import RESULTS_DIR
from dataset import image_transforms
from models import SwinTransformer
from utils import get_device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=RESULTS_DIR / "swin" / "best_model.pt")
    parser.add_argument("--device", choices=["auto", "mps", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    device = get_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    settings = checkpoint["model_config"]
    model = SwinTransformer(**settings).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    with Image.open(args.image) as image:
        x = image_transforms(settings["image_size"])(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        probabilities = model(x).softmax(dim=1)[0]
        values, indices = probabilities.topk(min(5, len(checkpoint["classes"])))
    for value, index in zip(values.cpu().tolist(), indices.cpu().tolist()):
        print(f"{checkpoint['classes'][index]}: {value:.2%}")


if __name__ == "__main__":
    main()
