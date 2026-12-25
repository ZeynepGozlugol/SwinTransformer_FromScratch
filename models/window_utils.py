import torch


def window_partition(x, window_size):
    B, H, W, C = x.shape
    M = window_size
    assert H % M == 0 and W % M == 0
    x = x.reshape(B, H // M, M, W // M, M, C)
    x = x.permute(0, 1, 3, 2, 4, 5)
    return x.reshape(-1, M, M, C)


def window_reverse(windows, window_size, H, W):
    M = window_size
    C = windows.shape[-1]
    num_windows = (H // M) * (W // M)
    B = windows.shape[0] // num_windows
    x = windows.reshape(B, H // M, W // M, M, M, C)
    x = x.permute(0, 1, 3, 2, 4, 5)
    return x.reshape(B, H, W, C)


def cyclic_shift(x, shift_size):
    return torch.roll(x, shifts=(-shift_size, -shift_size), dims=(1, 2))


def reverse_cyclic_shift(x, shift_size):
    return torch.roll(x, shifts=(shift_size, shift_size), dims=(1, 2))
