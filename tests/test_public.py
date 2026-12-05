# PROVIDED / DO NOT MODIFY: tests/test_public.py
"""Basic checks for the five required TODOs."""
import math
import unittest
import torch
from model_config import GPTConfig
import model


class GPTStudentTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.config = GPTConfig(n_layer=2, n_embd=32, n_head=4,
                                block_size=8, vocab_size=256, dropout=0.0)

    def test_00_batch_targets(self):
        source = torch.arange(100, dtype=torch.long)
        x, y = model.get_batch(source, batch_size=3, block_size=8)
        self.assertTrue(torch.equal(y, x + 1))

    def test_2a_masked_attention(self):
        attn = model.CausalSelfAttention(self.config).eval()
        inp = torch.randn(1, 6, 32)
        other = inp.clone()
        other[:, 3:] += 100
        with torch.no_grad():
            a, b = attn(inp), attn(other)
        self.assertEqual(a.shape, inp.shape)
        self.assertTrue(torch.allclose(a[:, :3], b[:, :3], atol=1e-5, rtol=1e-5),
                        "Earlier tokens must not see later tokens.")

    def test_2b_transformer_block(self):
        block = model.Block(self.config).eval()
        x = torch.randn(2, 5, 32)
        with torch.no_grad():
            y = block(x)
        self.assertEqual(y.shape, x.shape)
        self.assertTrue(torch.isfinite(y).all())
        torch.testing.assert_close(y.mean(dim=-1), torch.zeros_like(y.mean(dim=-1)),
                                   atol=1e-5, rtol=0)

    def test_2c_next_token_scores(self):
        network = model.GPT(self.config).eval()
        x = torch.randint(0, 256, (2, 8))
        with torch.no_grad():
            scores = network(x)
        self.assertEqual(tuple(scores.shape), (2, 8, 256))
        self.assertTrue(torch.isfinite(scores).all())

    def test_2d_cross_entropy(self):
        scores = torch.zeros(2, 3, 256)
        targets = torch.randint(0, 256, (2, 3))
        loss = model.causal_lm_loss(scores, targets)
        self.assertAlmostEqual(loss.item(), math.log(256), places=5)

    def test_2e_text_generation(self):
        network = model.GPT(self.config).eval()
        prompt = torch.tensor([[1, 2, 3]])
        out = model.generate(network, prompt, max_new_tokens=4)
        self.assertEqual(tuple(out.shape), (1, 7))
        self.assertTrue(torch.equal(out[:, :3], prompt))


if __name__ == '__main__':
    unittest.main()
