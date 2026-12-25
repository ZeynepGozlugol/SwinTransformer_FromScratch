from torch import nn
from .mlp import MLP
from .window_utils import window_partition, window_reverse, cyclic_shift, reverse_cyclic_shift
from .window_attention import WindowAttention
from .attention_mask import create_attention_mask


class SwinTransformerBlock(nn.Module):
    def __init__(self, dim, input_resolution, num_heads, window_size=4,
                 shift_size=0, mlp_ratio=4):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        H, W = input_resolution
        if min(H, W) <= window_size:
            window_size = min(H, W)
            shift_size = 0
        self.window_size = window_size
        self.shift_size = shift_size
        assert 0 <= shift_size < window_size
        assert H % window_size == 0 and W % window_size == 0
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, window_size, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, mlp_ratio)
        mask = create_attention_mask(H, W, window_size, shift_size)
        self.register_buffer("attn_mask", mask)

    def forward(self, x):
        H, W = self.input_resolution
        B, N, C = x.shape
        assert N == H * W and C == self.dim
        shortcut = x
        x = self.norm1(x).reshape(B, H, W, C)
        if self.shift_size > 0:
            x = cyclic_shift(x, self.shift_size)
        windows = window_partition(x, self.window_size)
        windows = windows.reshape(-1, self.window_size ** 2, C)
        windows = self.attn(windows, mask=self.attn_mask)
        windows = windows.reshape(-1, self.window_size, self.window_size, C)
        x = window_reverse(windows, self.window_size, H, W)
        if self.shift_size > 0:
            x = reverse_cyclic_shift(x, self.shift_size)
        x = x.reshape(B, H * W, C)
        x = shortcut + x
        x = x + self.mlp(self.norm2(x))
        return x
