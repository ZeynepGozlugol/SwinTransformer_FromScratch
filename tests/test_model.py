import unittest
import torch
from config import model_config
from dataset import stratified_split
from models import SwinTransformer
from models.window_utils import window_partition, window_reverse, cyclic_shift, reverse_cyclic_shift
from models.relative_position import RelativePositionBias
from models.attention_mask import create_attention_mask
from models.swin_block import SwinTransformerBlock
from models.window_attention import WindowAttention


class ModelTests(unittest.TestCase):
    def test_window_reverse(self):
        x = torch.arange(2 * 8 * 8 * 3).reshape(2, 8, 8, 3)
        self.assertTrue(torch.equal(x, window_reverse(window_partition(x, 4), 4, 8, 8)))
        self.assertTrue(torch.equal(x, reverse_cyclic_shift(cyclic_shift(x, 2), 2)))

    def test_position_bias(self):
        bias = RelativePositionBias(4, 3)
        self.assertEqual(tuple(bias().shape), (1, 3, 16, 16))
        self.assertEqual(bias.relative_position_index.unique().numel(), 49)
        self.assertTrue((bias.relative_position_index.diag() == 24).all())
        bias().sum().backward()
        self.assertIsNotNone(bias.bias_table.grad)

    def test_mask(self):
        mask = create_attention_mask(32, 32, 4, 2)
        self.assertEqual(tuple(mask.shape), (64, 16, 16))
        self.assertTrue((mask[0] == 0).all())
        self.assertEqual(int((mask[-1] == -100).sum()), 192)
        self.assertTrue((mask.diagonal(dim1=-2, dim2=-1) == 0).all())
        self.assertIsNone(create_attention_mask(32, 32, 4, 0))
        weights = (torch.zeros(64, 3, 16, 16) + mask.unsqueeze(1)).softmax(-1)
        self.assertTrue((weights[mask.unsqueeze(1).expand_as(weights) == -100] < 1e-10).all())

    def test_batch_mask(self):
        attention = WindowAttention(48, 4, 3).eval()
        x = torch.randn(8, 16, 48)
        mask = create_attention_mask(8, 8, 4, 2)
        with torch.no_grad():
            result = attention(x, mask)
            separate = torch.cat([attention(x[:4], mask), attention(x[4:], mask)])
        self.assertTrue(torch.allclose(result, separate, atol=1e-6, rtol=1e-5))

    def test_block(self):
        block = SwinTransformerBlock(48, (32, 32), 3, 4, 2)
        self.assertEqual(sum(p.numel() for p in block.parameters()), 28419)
        self.assertEqual(tuple(block(torch.randn(2, 1024, 48)).shape), (2, 1024, 48))
        last = SwinTransformerBlock(384, (4, 4), 24, 4, 2)
        self.assertEqual(last.shift_size, 0)

    def test_full_model(self):
        for use_shift in (True, False):
            model = SwinTransformer(**model_config(use_shift=use_shift))
            with torch.no_grad():
                self.assertEqual(tuple(model(torch.randn(1, 3, 128, 128)).shape), (1, 101))

    def test_split(self):
        labels = [0] * 31 + [1] * 55 + [2] * 100
        splits = stratified_split(labels)
        all_indices = sum(splits.values(), [])
        self.assertEqual(sorted(all_indices), list(range(len(labels))))
        self.assertEqual(splits, stratified_split(labels))
        for indices in splits.values():
            self.assertEqual({labels[i] for i in indices}, {0, 1, 2})


if __name__ == "__main__":
    unittest.main()
