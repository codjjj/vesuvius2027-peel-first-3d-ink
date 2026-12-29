"""DDP and single-GPU training engines for LocalizedReaderV5 and SignedFiberHead."""

from .dataset import (
    CLASS_AIR_CRACK,
    CLASS_IGNORE,
    CLASS_INK,
    CLASS_SHEET_BG,
    ScrollBalancedSampler,
    ShardDatasetSpec,
    SlabShardDataset,
    discover_shards,
    load_shard,
    save_shard_npz,
)

__all__ = [
    "CLASS_AIR_CRACK",
    "CLASS_IGNORE",
    "CLASS_INK",
    "CLASS_SHEET_BG",
    "ScrollBalancedSampler",
    "ShardDatasetSpec",
    "SlabShardDataset",
    "discover_shards",
    "load_shard",
    "save_shard_npz",
]
