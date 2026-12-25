import torch
from .window_utils import window_partition


def create_attention_mask(H, W, window_size, shift_size):
    if shift_size == 0:
        return None
    M = window_size
    assert H % M == 0 and W % M == 0
    assert 0 < shift_size < M
    img_mask = torch.zeros(1, H, W, 1)
    slices = (slice(0, -M), slice(-M, -shift_size), slice(-shift_size, None))
    count = 0
    for h in slices:
        for w in slices:
            img_mask[:, h, w, :] = count
            count += 1
    mask_windows = window_partition(img_mask, M).reshape(-1, M * M)
    differences = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
    return differences.masked_fill(differences != 0, -100.0)
