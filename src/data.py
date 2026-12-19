import os
import random
from pathlib import Path
from typing import Optional

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import numpy as np

from datasets import load_dataset
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, DataCollatorForLanguageModeling
from torch.utils.data import (
    DataLoader,
    Dataset,
    DistributedSampler,
    IterableDataset,
    get_worker_info,
)


def get_tokenizer() -> AutoTokenizer:
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


class CachedBlockDataset(Dataset):
    def __init__(self, blocks: list):
        self.blocks = blocks

    def __len__(self) -> int:
        return len(self.blocks)

    def __getitem__(self, idx: int) -> dict:
        return {"input_ids": self.blocks[idx]}


class PackedStreamingDataset(IterableDataset):
    def __init__(
        self,
        iterable,
        seq_len: int,
        eos_id: int,
        rank: int = 0,
        world_size: int = 1,
        max_blocks: Optional[int] = None,
    ):
        self.iterable = iterable
        self.seq_len = seq_len
        self.eos_id = eos_id
        self.rank = rank
        self.world_size = world_size
        self.max_blocks = max_blocks
        self.epoch = 0

    def set_shard(self, rank: int, world_size: int):
        self.rank = rank
        self.world_size = world_size

    def set_epoch(self, epoch: int):
        self.epoch = epoch
        if hasattr(self.iterable, "set_epoch"):
            self.iterable.set_epoch(epoch)

    def __iter__(self):
        worker_info = get_worker_info()
        if worker_info is not None:
            num_workers = worker_info.num_workers
            worker_id = worker_info.id
            shard_rank = self.rank * num_workers + worker_id
            shard_world = self.world_size * num_workers
        else:
            shard_rank = self.rank
            shard_world = self.world_size

        buffer = []
        pos, block_idx = 0, 0
        for example in self.iterable:
            ids = example["input_ids"]
            if ids:
                buffer.extend(ids)
                buffer.append(self.eos_id)
            while len(buffer) - pos >= self.seq_len:
                if block_idx % shard_world == shard_rank:
                    yield {"input_ids": buffer[pos : pos + self.seq_len]}
                pos += self.seq_len
                block_idx += 1
                if self.max_blocks and block_idx >= self.max_blocks:
                    return
            if pos > 0:
                buffer = buffer[pos:]
                pos = 0


def _pack_iterable_to_blocks(
    iterable, seq_len: int, eos_id: int, max_blocks: Optional[int] = None
) -> list:
    blocks, buffer = [], []
    pos = 0
    for example in iterable:
        ids = example["input_ids"]
        if ids:
            buffer.extend(ids)
            buffer.append(eos_id)
        while len(buffer) - pos >= seq_len:
            blocks.append(buffer[pos : pos + seq_len])
            pos += seq_len
            if max_blocks and len(blocks) >= max_blocks:
                return blocks
        if pos > 0:
            buffer = buffer[pos:]
            pos = 0
    return blocks


def download_dataset(
    down_dir: Path, target_folder: str, cache_folder: str, repo_id: str
) -> Path:
    target_dir = down_dir / target_folder
    cache_dir = down_dir / cache_folder

    os.makedirs(target_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)

    existing = list(target_dir.rglob("*.parquet"))
    if existing:
        print(
            f"Dataset already present at {target_dir} ({len(existing)} parquet files)"
        )
        return target_dir

    print(f"Checking for dataset {repo_id}...")

    snapshot_download(
        repo_id,
        repo_type="dataset",
        cache_dir=str(cache_dir),
        local_dir=str(target_dir),
        local_dir_use_symlinks=False,
    )
    return target_dir


class _TokenizeFn:
    def __init__(
        self, tokenizer: AutoTokenizer, return_special_tokens_mask: bool = False
    ):
        self.tokenizer = tokenizer
        self.return_special_tokens_mask = return_special_tokens_mask

    def __call__(self, example):
        return self.tokenizer(
            example["text"],
            truncation=False,
            add_special_tokens=False,
            return_special_tokens_mask=self.return_special_tokens_mask,
        )


def create_datasets(
    tokenizer: AutoTokenizer,
    data_path: str,
    seq_len: int = 512,
    hf_dataset_name: str = "Marcus2112/minipile_density-proportioned_pico",  # Earlier tests used this dataset, it was too small tho
    streaming: bool = False,
    val_docs: int = 500,
    seed: int = 42,
    shuffle_buffer_size: int = 10000,
    cache_val: bool = True,
):
    if streaming:
        raw = load_dataset(hf_dataset_name, split="train", streaming=True)
        columns = raw.column_names
        tokenize_stream = _TokenizeFn(tokenizer, return_special_tokens_mask=False)

        map_kwargs = {"batched": True}
        if columns:
            map_kwargs["remove_columns"] = columns

        train_stream = raw.skip(val_docs)
        if shuffle_buffer_size > 0:
            train_stream = train_stream.shuffle(
                seed=seed, buffer_size=shuffle_buffer_size
            )

        train_tok = train_stream.map(tokenize_stream, **map_kwargs)
        val_tok = raw.take(val_docs).map(tokenize_stream, **map_kwargs)
        eos_id = tokenizer.eos_token_id

        train_ds = PackedStreamingDataset(train_tok, seq_len, eos_id)
        if cache_val:
            val_blocks = _pack_iterable_to_blocks(val_tok, seq_len, eos_id)
            val_ds = CachedBlockDataset(val_blocks)
        else:
            val_ds = PackedStreamingDataset(val_tok, seq_len, eos_id)
        return train_ds, val_ds

    down_dir = Path(data_path).parent
    target_folder = Path(data_path).name
    cache_folder = f"{target_folder}_Cache"

    dataset_dir = download_dataset(
        down_dir=down_dir,
        target_folder=target_folder,
        cache_folder=cache_folder,
        repo_id=hf_dataset_name,
    )

    dataset_format = "parquet"
    train_dataset = load_dataset(
        "parquet",
        data_files={
            "train": str(dataset_dir / "data" / f"train-*.{dataset_format}"),
        },
        cache_dir=str(dataset_dir.parent / cache_folder),
        split="train",
    )

    val_dataset = load_dataset(
        "parquet",
        data_files={
            "validation": str(dataset_dir / "data" / f"validation-*.{dataset_format}"),
        },
        cache_dir=str(dataset_dir.parent / cache_folder),
        split="validation",
    )

    def tokenize(example):
        return tokenizer(
            example["text"],
            truncation=False,
            add_special_tokens=False,
            return_special_tokens_mask=True,
        )

    train_dataset = train_dataset.map(
        tokenize, batched=True, remove_columns=train_dataset.column_names
    )
    val_dataset = val_dataset.map(
        tokenize, batched=True, remove_columns=val_dataset.column_names
    )

    eos_id = tokenizer.eos_token_id

    def pack(examples):
        flat = []
        for ids in examples["input_ids"]:
            flat.extend(ids)
            flat.append(eos_id)
        n_blocks = len(flat) // seq_len
        return {
            "input_ids": [
                flat[i * seq_len : (i + 1) * seq_len] for i in range(n_blocks)
            ]
        }

    train_dataset = train_dataset.map(
        pack,
        batched=True,
        batch_size=1000,
        remove_columns=train_dataset.column_names,
        desc="Packing train documents",
    )
    val_dataset = val_dataset.map(
        pack,
        batched=True,
        batch_size=1000,
        remove_columns=val_dataset.column_names,
        desc="Packing validation documents",
    )

    return train_dataset, val_dataset


def _seed_worker(worker_id: int):
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_dataloader(
    dataset,
    tokenizer: AutoTokenizer,
    batch_size: int = 8,
    shuffle: bool = True,
    num_replicas: int = 1,
    rank: int = 0,
    seed: int = 42,
    num_workers: Optional[int] = None,
) -> DataLoader:
    collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=False, pad_to_multiple_of=8
    )

    pin_memory = torch.cuda.is_available()
    generator = torch.Generator()
    generator.manual_seed(seed + rank)

    if isinstance(dataset, IterableDataset):
        dataset.set_shard(rank, num_replicas)
        workers = (1 if shuffle else 0) if num_workers is None else num_workers
        loader_kwargs = dict(
            batch_size=batch_size,
            num_workers=workers,
            pin_memory=pin_memory,
            drop_last=shuffle,
            collate_fn=collator,
            worker_init_fn=_seed_worker if workers > 0 else None,
            generator=generator,
        )
        if workers > 0:
            loader_kwargs["prefetch_factor"] = 4
        return DataLoader(dataset, **loader_kwargs)

    sampler = DistributedSampler(
        dataset,
        num_replicas=num_replicas,
        rank=rank,
        shuffle=shuffle,
        seed=seed,
        drop_last=shuffle,
    )

    if num_workers is None:
        # num_workers=0 avoids spawning idle persistent workers
        # and IPC pickling overhead (esp. with Colab-related applications)
        if isinstance(dataset, CachedBlockDataset) or len(dataset) == 0:
            workers = 0
        else:
            workers = 2
    else:
        workers = num_workers
    loader_kwargs = dict(
        batch_size=batch_size,
        sampler=sampler,
        num_workers=workers,
        pin_memory=pin_memory,
        collate_fn=collator,
        worker_init_fn=_seed_worker if workers > 0 else None,
        generator=generator,
    )
    if workers > 0:
        loader_kwargs["persistent_workers"] = True
    return DataLoader(dataset, **loader_kwargs)
