from torch import nn
from .patch_embedding import PatchEmbedding
from .swin_stage import SwinStage


class SwinTransformer(nn.Module):
    def __init__(self, image_size=128, patch_size=4, window_size=4,
                 embed_dim=48, depths=(2, 2, 2, 2),
                 num_heads=(3, 6, 12, 24), mlp_ratio=4,
                 num_classes=101, use_shift=True):
        super().__init__()
        assert image_size % patch_size == 0
        assert len(depths) == len(num_heads)
        self.image_size = image_size
        self.patch_embed = PatchEmbedding(patch_size, 3, embed_dim)
        resolution = image_size // patch_size
        self.stages = nn.ModuleList()
        for i, depth in enumerate(depths):
            dim = embed_dim * 2 ** i
            self.stages.append(SwinStage(dim, (resolution, resolution), depth,
                                         num_heads[i], window_size, mlp_ratio,
                                         downsample=i < len(depths) - 1,
                                         use_shift=use_shift))
            resolution //= 2
        final_dim = embed_dim * 2 ** (len(depths) - 1)
        self.norm = nn.LayerNorm(final_dim)
        self.head = nn.Linear(final_dim, num_classes)
        self.apply(self.init_weights)

    @staticmethod
    def init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward_features(self, x):
        assert x.shape[-2:] == (self.image_size, self.image_size)
        x = self.patch_embed(x)
        for stage in self.stages:
            x = stage(x)
        x = self.norm(x)
        return x.mean(dim=1)

    def forward(self, x):
        return self.head(self.forward_features(x))
