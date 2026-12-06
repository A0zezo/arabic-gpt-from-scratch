import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from minigpt.model import GPT


def tiny_model(vocab=32, block=16):
    torch.manual_seed(0)
    return GPT(vocab_size=vocab, block_size=block, n_layer=2, n_head=2, n_embd=16, dropout=0.0)


class TestShapes(unittest.TestCase):
    def test_logits_shape(self):
        m = tiny_model()
        idx = torch.randint(0, 32, (3, 16))
        logits, loss = m(idx)
        self.assertEqual(tuple(logits.shape), (3, 16, 32))
        self.assertIsNone(loss)

    def test_loss_is_finite(self):
        m = tiny_model()
        idx = torch.randint(0, 32, (2, 16))
        _, loss = m(idx, idx)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(loss.item(), 0.0)

    def test_parameter_count(self):
        m = tiny_model(vocab=32, block=16)
        self.assertEqual(m.num_params(), sum(p.numel() for p in m.parameters()))
        self.assertGreater(m.num_params(), 0)

    def test_sequence_longer_than_block_is_rejected(self):
        m = tiny_model(block=8)
        with self.assertRaises(ValueError):
            m(torch.randint(0, 32, (1, 9)))

    def test_gradients_flow(self):
        m = tiny_model()
        idx = torch.randint(0, 32, (2, 16))
        _, loss = m(idx, idx)
        loss.backward()
        self.assertTrue(all(p.grad is not None and p.grad.abs().sum().item() > 0
                            for p in m.parameters()))

    def test_causal_mask_hides_future_tokens(self):
        """Changing the last token must not change logits at earlier positions."""
        m = tiny_model().eval()
        idx = torch.randint(0, 32, (1, 16))
        idx2 = idx.clone()
        idx2[0, -1] = (int(idx2[0, -1]) + 5) % 32
        with torch.no_grad():
            a, _ = m(idx)
            b, _ = m(idx2)
        self.assertTrue(torch.allclose(a[0, :-1], b[0, :-1], atol=1e-6))
        self.assertFalse(torch.allclose(a[0, -1], b[0, -1], atol=1e-6))


class TestSampler(unittest.TestCase):
    def test_generation_length(self):
        m = tiny_model()
        out = m.generate(torch.zeros((1, 4), dtype=torch.long), max_new_tokens=10, temperature=1.0)
        self.assertEqual(tuple(out.shape), (1, 14))

    def test_greedy_is_deterministic(self):
        m = tiny_model()
        start = torch.zeros((1, 4), dtype=torch.long)
        self.assertTrue(torch.equal(m.generate(start, 8, temperature=0.0),
                                    m.generate(start, 8, temperature=0.0)))

    def test_sampling_is_reproducible_with_seed(self):
        m = tiny_model()
        start = torch.zeros((1, 4), dtype=torch.long)
        a = m.generate(start, 8, temperature=1.0, top_k=10, generator=torch.Generator().manual_seed(7))
        b = m.generate(start, 8, temperature=1.0, top_k=10, generator=torch.Generator().manual_seed(7))
        self.assertTrue(torch.equal(a, b))

    def test_generated_ids_are_in_vocab(self):
        m = tiny_model(vocab=32)
        out = m.generate(torch.zeros((1, 4), dtype=torch.long), 20, temperature=0.9, top_k=8)
        self.assertGreaterEqual(int(out.min()), 0)
        self.assertLess(int(out.max()), 32)

    def test_context_is_truncated_to_block_size(self):
        m = tiny_model(block=8)
        out = m.generate(torch.zeros((1, 20), dtype=torch.long), 4, temperature=0.0)
        self.assertEqual(tuple(out.shape), (1, 24))


if __name__ == "__main__":
    unittest.main()
