"""Merkle-style hashes for bakes (BLENDER_PLAN.md §3)."""

from __future__ import annotations

import hashlib
import json


def _canon(obj):
    if isinstance(obj, float):
        # Round so a slider value that prints the same never changes a hash (0.6 vs 0.6000000238 from float32).
        return float(f"{obj:.6g}")
    if isinstance(obj, dict):
        return {str(k): _canon(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_canon(v) for v in obj]
    return obj


def stable_hash(obj, length: int = 12) -> str:
    """Short hex hash of a JSON-able object; key order and float noise don't matter."""
    text = json.dumps(_canon(obj), sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:length]


def node_hash(node_type: str, node_version: int, settings: dict, input_hashes: dict) -> str:
    """hash(node type, node version, result-changing settings, input handles' hashes)."""
    return stable_hash(dict(t=node_type, v=node_version, s=settings, i=input_hashes))


def output_hash(node_hash_: str, socket: str) -> str:
    return stable_hash([node_hash_, socket])
