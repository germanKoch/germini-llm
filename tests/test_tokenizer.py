import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from germini_llm.tokenizer import train_tokenizer


class TokenizerTests(unittest.TestCase):
    def test_trains_on_both_text_columns_and_preserves_unseen_bytes(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name, word in (("cosmopedia-v2", "axolotl"), ("fineweb-edu-dedup", "narwhal")):
                table = pa.table({"text": [word, word], "prompt": ["metadataonly"] * 2})
                pq.write_table(table, root / f"{name}.parquet")
            output = root / "tokenizer" / "test.json"
            train_tokenizer(root, output)
            tokenizer = Tokenizer.from_file(str(output))

        for word in ("axolotl", "narwhal"):
            self.assertEqual(tokenizer.encode(word).tokens, [word])
        self.assertIsNone(tokenizer.token_to_id("metadataonly"))
        self.assertEqual(tokenizer.token_to_id("<eos>"), 3)
        text = "  Привет, мир! 🐈\n"
        ids = tokenizer.encode(text).ids
        self.assertNotIn(tokenizer.token_to_id("<unk>"), ids)
        self.assertEqual(tokenizer.decode(ids), text)
