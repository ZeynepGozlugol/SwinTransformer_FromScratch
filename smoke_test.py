import argparse
import torch
from torch import nn
from config import model_config
from models import SwinTransformer
from utils import get_device, count_parameters, set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["auto", "mps", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    set_seed(42)
    device = get_device(args.device)
    model = SwinTransformer(**model_config()).to(device)
    x = torch.randn(args.batch_size, 3, 128, 128, device=device)
    y = torch.randint(0, 101, (args.batch_size,), device=device)
    print("Device:", device)
    print("Input:", tuple(x.shape))
    print("Parameters:", count_parameters(model))
    with torch.no_grad():
        features = model.patch_embed(x)
        print("Patch Embedding:", tuple(features.shape))
        for i, stage in enumerate(model.stages):
            for j, block in enumerate(stage.blocks):
                features = block(features)
                print(f"Stage {i + 1} Block {j + 1} (shift={block.shift_size}):", tuple(features.shape))
            if stage.downsample is not None:
                features = stage.downsample(features, *stage.input_resolution)
                print("Patch Merging:", tuple(features.shape))
        print("Pooling:", tuple(model.norm(features).mean(dim=1).shape))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
    optimizer.zero_grad()
    logits = model(x)
    loss = nn.CrossEntropyLoss()(logits, y)
    loss.backward()
    valid = all(p.grad is not None and torch.isfinite(p.grad).all().item()
                for p in model.parameters() if p.requires_grad)
    assert logits.shape == (args.batch_size, 101) and valid
    optimizer.step()
    print("Output:", tuple(logits.shape))
    print("Loss:", loss.item())
    print("Gradients valid:", valid)
    print("Optimizer step: OK")


if __name__ == "__main__":
    main()
