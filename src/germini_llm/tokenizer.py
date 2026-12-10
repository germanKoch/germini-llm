from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

from germini_llm.config import RESOURCE_DIR, TOKENIZER_PATH


def text_batches(train_dir: Path) -> Iterator[list[str]]:
    for name in ("cosmopedia-v2.parquet", "fineweb-edu-dedup.parquet"):
        with pq.ParquetFile(train_dir / name) as parquet:
            for batch in parquet.iter_batches(batch_size=256, columns=["text"], use_threads=False):
                yield batch.column(0).to_pylist()


def train_tokenizer(train_dir: Path, output_path: Path) -> None:
    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(
        vocab_size=8192,
        special_tokens=["<unk>", "<pad>", "<bos>", "<eos>"],
        initial_alphabet=ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(text_batches(train_dir), trainer=trainer)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_path.parent) as temp_dir:
        staged = Path(temp_dir) / output_path.name
        tokenizer.save(str(staged))
        staged.replace(output_path)


if __name__ == "__main__":
    train_tokenizer(RESOURCE_DIR / "pretrain_data" / "train", TOKENIZER_PATH)
    print(f"Saved tokenizer to {TOKENIZER_PATH}")
