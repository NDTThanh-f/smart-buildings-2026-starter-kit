"""Deterministic helpers for splitting work across concurrent sessions."""

from __future__ import annotations


def select_shard(
    items: list[tuple[str, str]],
    shard_index: int = 0,
    total_shards: int = 1,
) -> list[tuple[str, str]]:
    """Return one deterministic, disjoint shard of an ordered item list."""
    if total_shards <= 0:
        raise ValueError(f"total_shards must be >= 1, got {total_shards}")
    if shard_index < 0 or shard_index >= total_shards:
        raise ValueError(
            f"shard_index must be in [0, {total_shards - 1}], got {shard_index}"
        )
    return [item for idx, item in enumerate(items) if idx % total_shards == shard_index]
