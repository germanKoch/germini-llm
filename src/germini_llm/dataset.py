from array import array
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch import Tensor
from torch.utils.data import Dataset

from .config import RESOURCE_DIR, TOKENIZER_PATH
from .tokenizer import text_batches


class PretrainDataset(Dataset[Tensor]):
    """Keep one tokenized split in RAM. Neighboring blocks share one context token."""

    def __init__(
        self,
        data_dir: Path = RESOURCE_DIR / "pretrain_data",
        split: str = "train",
        seq_len: int = 512,
        tokenizer_path: Path = TOKENIZER_PATH,
    ) -> None:
        if seq_len < 2:
            raise ValueError("seq_len must be at least 2 for next-token prediction")
        if split not in ("train", "validation"):
            raise ValueError("split must be 'train' or 'validation'")

        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        eos_id = tokenizer.token_to_id("<eos>")
        if eos_id is None:
            raise ValueError("The pretraining tokenizer must define <eos>")

        self.seq_len = seq_len
        self.tokens = array("I")
        for texts in text_batches(Path(data_dir) / split):
            for document in tokenizer.encode_batch(texts, add_special_tokens=False):
                self.tokens.extend(document.ids)
                self.tokens.append(eos_id)
        self.num_tokens = len(self.tokens)

    def __len__(self) -> int:
        return max(0, (self.num_tokens - 1) // (self.seq_len - 1))

    def __getitem__(self, index: int) -> Tensor:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        start = index * (self.seq_len - 1)
        return torch.tensor(self.tokens[start : start + self.seq_len], dtype=torch.long)
