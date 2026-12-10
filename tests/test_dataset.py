import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from torch.utils.data import DataLoader, DistributedSampler

from germini_llm.dataset import PretrainDataset


class PretrainDatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for split, cosmo, fineweb in (
            ("train", ["a b", "c"], ["d e f", "g h"]),
            ("validation", ["v"], ["v"]),
        ):
            directory = self.root / split
            directory.mkdir()
            for name, texts in (("cosmopedia-v2", cosmo), ("fineweb-edu-dedup", fineweb)):
                table = pa.table({"text": texts, "prompt": ["ignored"] * len(texts)})
                pq.write_table(table, directory / f"{name}.parquet")
        words = ["<unk>", "<pad>", "<bos>", "<eos>", *"abcdefghv"]
        vocab = {word: i for i, word in enumerate(words)}
        tokenizer = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
        tokenizer.pre_tokenizer = WhitespaceSplit()
        self.tokenizer_path = self.root / "tokenizer.json"
        tokenizer.save(str(self.tokenizer_path))

    def dataset(self, seq_len: int, split: str = "train") -> PretrainDataset:
        return PretrainDataset(
            self.root, split=split, seq_len=seq_len, tokenizer_path=self.tokenizer_path
        )

    def test_packs_docs_with_eos_and_preserves_targets_at_block_boundaries(self) -> None:
        train = self.dataset(seq_len=4)
        self.assertEqual(train.num_tokens, 12)
        self.assertEqual(len(train), 3)
        batch = next(iter(DataLoader(train, batch_size=3)))
        # a b EOS c EOS d e f EOS g h EOS; the final h/EOS form a short tail.
        expected = torch.tensor([[4, 5, 3, 6], [6, 3, 7, 8], [8, 9, 3, 10]])
        torch.testing.assert_close(batch, expected)
        torch.testing.assert_close(train[-1], expected[-1])
        validation = self.dataset(seq_len=4, split="validation")
        self.assertEqual(len(validation), 1)
        self.assertEqual(validation[0].tolist(), [12, 3, 12, 3])
        with self.assertRaises(IndexError):
            train[len(train)]
        too_short = self.dataset(seq_len=5, split="validation")
        self.assertEqual(len(too_short), 0)
        with self.assertRaises(IndexError):
            too_short[0]

    def test_ranks_load_disjoint_examples_from_the_same_dataset(self) -> None:
        train = self.dataset(seq_len=2)
        selected = []
        for rank in range(4):
            sampler = DistributedSampler(train, num_replicas=4, rank=rank, seed=7, drop_last=True)
            sampler.set_epoch(1)
            indices = list(sampler)
            batch = next(iter(DataLoader(train, batch_size=2, sampler=sampler)))
            torch.testing.assert_close(batch, torch.stack([train[i] for i in indices]))
            selected.extend(indices)
        self.assertEqual(len(selected), 8)
        self.assertEqual(len(set(selected)), len(selected))

    def test_reads_examples_from_ram_after_source_files_are_removed(self) -> None:
        train = self.dataset(seq_len=4)
        for path in (self.root / "train").glob("*.parquet"):
            path.unlink()
        self.assertEqual(train[0].tolist(), [4, 5, 3, 6])
        self.assertEqual(train[1].tolist(), [6, 3, 7, 8])
