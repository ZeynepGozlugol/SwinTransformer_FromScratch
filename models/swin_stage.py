from torch import nn
from .swin_block import SwinTransformerBlock
from .patch_merging import PatchMerging


class SwinStage(nn.Module):
    def __init__(self, dim, input_resolution, depth, num_heads, window_size,
                 mlp_ratio=4, downsample=True, use_shift=True):
        super().__init__()
        self.input_resolution = input_resolution
        self.blocks = nn.ModuleList()
        for i in range(depth):
            shift_size = window_size // 2 if use_shift and i % 2 == 1 else 0
            self.blocks.append(SwinTransformerBlock(dim, input_resolution,
                                                    num_heads, window_size,
                                                    shift_size, mlp_ratio))
        self.downsample = PatchMerging(dim) if downsample else None

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        if self.downsample is not None:
            x = self.downsample(x, *self.input_resolution)
        return x
