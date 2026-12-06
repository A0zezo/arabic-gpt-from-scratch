import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from minigpt.tokenizer import BPETokenizer

SAMPLE = "قال الملك: يا شهرزاد، حدثيني حديثا. ثم نام.\nوفي الصباح جاء أخوه."


class TestTokenizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = BPETokenizer.train(SAMPLE * 20, num_merges=40, min_freq=1)

    def test_roundtrip(self):
        self.assertEqual(self.tok.decode(self.tok.encode(SAMPLE)), SAMPLE)

    def test_vocab_and_merges(self):
        self.assertGreater(len(self.tok), 30)
        for a, b in self.tok.merges:
            self.assertIn(a + b, self.tok.vocab)

    def test_ids_in_range(self):
        ids = self.tok.encode(SAMPLE)
        self.assertTrue(all(0 <= i < len(self.tok) for i in ids))

    def test_unknown_character_maps_to_unk(self):
        self.assertIn(self.tok.unk_id, self.tok.encode("قال 𐤀"))

    def test_save_load(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "tok.json")
            self.tok.save(p)
            other = BPETokenizer.load(p)
        self.assertEqual(other.vocab, self.tok.vocab)
        self.assertEqual(other.encode(SAMPLE), self.tok.encode(SAMPLE))

    def test_compression(self):
        text = SAMPLE * 20
        self.assertLess(len(self.tok.encode(text)), len(text))


if __name__ == "__main__":
    unittest.main()
