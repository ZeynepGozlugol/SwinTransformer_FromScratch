from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
IMAGE_SIZE = 128
PATCH_SIZE = 4
WINDOW_SIZE = 4
EMBED_DIM = 48
DEPTHS = (2, 2, 2, 2)
NUM_HEADS = (3, 6, 12, 24)
MLP_RATIO = 4
NUM_CLASSES = 101
BATCH_SIZE = 8
EPOCHS = 20
LEARNING_RATE = 0.0003
WEIGHT_DECAY = 0.05
SEED = 42
NUM_WORKERS = 0


def model_config(num_classes=NUM_CLASSES, use_shift=True):
    return dict(image_size=IMAGE_SIZE, patch_size=PATCH_SIZE,
                window_size=WINDOW_SIZE, embed_dim=EMBED_DIM,
                depths=DEPTHS, num_heads=NUM_HEADS, mlp_ratio=MLP_RATIO,
                num_classes=num_classes, use_shift=use_shift)
