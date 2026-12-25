from torch import nn
from .relative_position import RelativePositionBias


class WindowAttention(nn.Module):
    def __init__(self, dim, window_size, num_heads):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, 3 * dim)
        self.position_bias = RelativePositionBias(window_size, num_heads)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, mask=None):
        B_windows, N, C = x.shape
        qkv = self.qkv(x)
        qkv = qkv.reshape(B_windows, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * self.scale
        scores = q @ k.transpose(-2, -1)
        scores = scores + self.position_bias()
        if mask is not None:
            nW = mask.shape[0]
            scores = scores.reshape(B_windows // nW, nW, self.num_heads, N, N)
            scores = scores + mask.unsqueeze(0).unsqueeze(2)
            scores = scores.reshape(-1, self.num_heads, N, N)
        attention_weights = scores.softmax(dim=-1)
        x = attention_weights @ v
        x = x.transpose(1, 2).reshape(B_windows, N, C)
        return self.proj(x)
