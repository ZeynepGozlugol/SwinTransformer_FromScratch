import torch
from torch import nn


class RelativePositionBias(nn.Module):
    def __init__(self, window_size, num_heads):
        super().__init__()
        self.window_size = window_size
        self.num_heads = num_heads
        M = window_size
        self.bias_table = nn.Parameter(torch.zeros((2 * M - 1) ** 2, num_heads))
        coords_h = torch.arange(M)
        coords_w = torch.arange(M)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"))
        coords = coords.flatten(1)
        relative_coords = coords[:, :, None] - coords[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords += M - 1
        relative_coords[:, :, 0] *= 2 * M - 1
        index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", index)
        nn.init.trunc_normal_(self.bias_table, std=0.02)

    def forward(self):
        N = self.window_size ** 2
        bias = self.bias_table[self.relative_position_index.reshape(-1)]
        bias = bias.reshape(N, N, self.num_heads)
        bias = bias.permute(2, 0, 1)
        return bias.unsqueeze(0)
