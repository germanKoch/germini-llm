"""Download the raw, bounded SmolLM-Corpus sample used for Germini pretraining."""

import argparse
import hashlib
import json
import random
from collections.abc import Iterator
from contextlib import ExitStack, closing
from itertools import batched, zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from tokenizers import Tokenizer

DATASET = "HuggingFaceTB/smollm-corpus"
REVISION = "3ba9d605774198c5868892d7a8deda78031a781f"
TOKENIZER = "HuggingFaceTB/cosmo2-tokenizer"
TOKENIZER_REVISION = "4ce2318a3628e77279c939ed6a9f3f03034402de"
OUTPUT = Path(__file__).resolve().parents[1] / "resource" / "pretrain_data"
SEED = 42


def source_batches(subset: str) -> Iterator[tuple[str, pa.RecordBatch]]:
    fs = HfFileSystem()
    pattern = f"datasets/{DATASET}@{REVISION}/{subset}/train-*.parquet"
    paths = sorted(fs.glob(pattern))
    random.Random(SEED).shuffle(paths)
    # Alternate batches from four shards. Synchronous range reads can stop
    # inside a shard without downloading the rest of the Parquet file.
    for group in batched(paths, 4):
        with ExitStack() as stack:
            readers = []
            for path in group:
                stream = stack.enter_context(fs.open(path, "rb", block_size=1 << 20))
                shard = stack.enter_context(pq.ParquetFile(stream, pre_buffer=False))
                readers.append(shard.iter_batches(batch_size=128, use_threads=False))
            for batches in zip_longest(*readers):
                for path, batch in zip(group, batches, strict=True):
                    if batch is not None:
                        yield Path(path).name, batch


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download_subset(
    subset: str,
    targets: dict[str, int],
    directory: Path,
    tokenizer: Tokenizer,
    seen: set[bytes],
) -> tuple[list[dict[str, str | int]], list[str]]:
    counts = dict.fromkeys(targets, 0)
    documents = dict.fromkeys(targets, 0)
    files = {split: Path(split) / f"{subset}.parquet" for split in targets}
    sources = set()
    with closing(source_batches(subset)) as batches, ExitStack() as stack:
        writers = {}
        for source, batch in batches:
            selected = {split: [] for split in targets}
            for index, text in enumerate(batch.column("text").to_pylist()):
                if not text or not text.strip():
                    continue
                digest = hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()
                split = "validation" if int.from_bytes(digest[:8], "big") % 100 < 2 else "train"
                if counts[split] >= targets[split] or digest in seen:
                    continue
                seen.add(digest)
                selected[split].append(index)
                # Count one future EOS per document. The raw text is kept intact.
                counts[split] += len(tokenizer.encode(text, add_special_tokens=False).ids) + 1
            for split, indices in selected.items():
                if not indices:
                    continue
                if split not in writers:
                    writer = pq.ParquetWriter(directory / files[split], batch.schema, compression="zstd")
                    writers[split] = stack.enter_context(writer)
                writers[split].write_batch(batch.take(pa.array(indices)))
                documents[split] += len(indices)
                sources.add(source)
            if all(counts[split] >= target for split, target in targets.items()):
                break
        else:
            raise RuntimeError(f"{subset} ended before reaching {targets}. Collected {counts}.")

    result = []
    for split, relative in files.items():
        file = directory / relative
        result.append({
            "path": str(relative), "documents": documents[split], "tokens": counts[split],
            "target_tokens": targets[split], "bytes": file.stat().st_size, "sha256": checksum(file),
        })
    print(f"{subset}: {documents} documents, {counts} reference tokens", flush=True)
    return result, sorted(sources)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--train-tokens", type=int, default=50_000_000)
    parser.add_argument("--validation-tokens", type=int, default=1_000_000)
    args = parser.parse_args()
    budgets = {"train": args.train_tokens, "validation": args.validation_tokens}
    if min(budgets.values()) < 5:
        parser.error("Each split needs at least 5 target tokens for the 80/20 mix")
    recipe = {
        "dataset": DATASET, "revision": REVISION, "seed": SEED, "targets": budgets,
        "reference_tokenizer": f"{TOKENIZER}@{TOKENIZER_REVISION}",
        "token_shares": {"fineweb-edu-dedup": 0.8, "cosmopedia-v2": 0.2},
        "validation_rule": "big_endian(blake2b_128(utf8(text))[:8]) % 100 < 2",
    }
    if args.output.exists():
        manifest_path = args.output / "manifest.json"
        if manifest_path.is_file():
            saved = json.loads(manifest_path.read_text(encoding="utf-8"))
            files = saved.get("files", [])
            if saved.get("recipe") == recipe and len(files) == 4 and all(
                (args.output / f["path"]).is_file() and checksum(args.output / f["path"]) == f["sha256"]
                for f in files
            ):
                print(f"Verified existing sample in {args.output}")
                return
        if not args.output.is_dir() or any(args.output.iterdir()):
            parser.error(f"{args.output} contains different or incomplete data. Choose another --output.")

    tokenizer = Tokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REVISION)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        staging = Path(tmp) / "sample"
        for split in budgets:
            (staging / split).mkdir(parents=True)
        seen = set()
        files = []
        shards = {}
        for subset in recipe["token_shares"]:
            targets = {
                split: (n // 5 if subset == "cosmopedia-v2" else n - n // 5)
                for split, n in budgets.items()
            }
            subset_files, shards[subset] = download_subset(
                subset, targets, staging, tokenizer, seen
            )
            files.extend(subset_files)
        manifest = {"recipe": recipe, "source_shards": shards, "files": files}
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        staging.rename(args.output)
    print(f"Ready in {args.output}")


if __name__ == "__main__":
    main()
