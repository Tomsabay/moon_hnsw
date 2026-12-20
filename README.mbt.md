# moon_hnsw

**Pure-MoonBit Hierarchical Navigable Small World (HNSW) Approximate Nearest-Neighbor Vector Search Engine with SQ8 & 1-Bit Binary Quantization, Metadata Filtering, and Deterministic `MHNSW1` Binary Snapshots.**

[![Apache-2.0 License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

`moon_hnsw` implements the [Malkov & Yashunin (2018) HNSW algorithm](https://arxiv.org/abs/1603.09320) natively in MoonBit (`v1.0.0-rc1`) with **zero external dependencies in the core library**, compiling cleanly across all four MoonBit targets (`wasm`, `wasm-gc`, `js`, `native`) and differentially verified against exact Python **`numpy`** ground truth across `Cosine`, `L2`, and `DotProduct`.

> 中文文档见 [README_ZH.md](README_ZH.md) · 项目立项与设计边界见 [PROPOSAL_CN.md](PROPOSAL_CN.md)

## Features

- **Faithful HNSW Multi-Layer Proximity Graph (`hnsw.mbt`)**:
  - Algorithm 1 (`INSERT`), Algorithm 2 (`SEARCH-LAYER`), Algorithm 4 (`SELECT-NEIGHBORS-HEURISTIC` diversity pruning with keep-pruned fallback), Algorithm 5 (`K-NN-SEARCH`)
  - Generation-stamped O(1) `visited_marks` array (zero per-query hash-set allocation!)
  - Cross-target deterministic `SplitMix64` PRNG for reproducible graph layers across WASM, JS, and Native
  - Supports **Cosine** (pre-normalized unit vectors), **Squared Euclidean (L2)**, and **Dot Product**
- **Production Vector DB Capabilities**:
  - Arbitrary `(key, value)` string metadata attachment per vector ID
  - **Graph-Preserving Filtered Search (`search_with_filter`)**: traverses non-matching & soft-deleted nodes as routing bridges so filtered recall never collapses
  - Soft deletes (`delete`) & atomic re-insert (`upsert`)
  - **Deterministic Binary Snapshot Persistence (`MHNSW1`, `codec.mbt`)**: serializes config, vectors, tombstones, UTF-8 metadata, and all multi-layer adjacency lists with full bounds-checked deserialization (`HnswError::InvalidBinary`)
- **Vector Quantization Suite (`quantize.mbt`)**:
  - **SQ8 Asymmetric Scalar Quantizer** (8× compression: `float64 -> uint8`, per-dimension affine calibration, asymmetric L2 & dot scoring)
  - **1-Bit Binary Quantizer + Two-Stage Exact Reranking** (64× compression into `UInt64` bit-packed words + SWAR popcount Hamming distance)

## Quick Start

```moonbit nocheck
///|
test "readme quickstart" {
  let cfg = @moon_hnsw.HnswConfig::new(
    4,
    metric=@moon_hnsw.Metric::Cosine,
    m=8,
    ef_construction=64,
    ef_search=32,
  )
  let idx = @moon_hnsw.HnswIndex::new(cfg)
  idx.insert(1, [1.0, 0.0, 0.0, 0.0], meta=[("topic", "arrow")])
  idx.insert(2, [0.95, 0.1, 0.0, 0.0], meta=[("topic", "hnsw")])
  idx.insert(3, [0.0, 0.0, 1.0, 0.0], meta=[("topic", "other")])

  let hits = idx.search([0.98, 0.05, 0.0, 0.0], 2)
  assert_eq(hits[0].id(), 2)
  assert_eq(hits[1].id(), 1)

  // Persist & restore MHNSW1 snapshot
  let snap = idx.to_bytes()
  let reloaded = @moon_hnsw.HnswIndex::from_bytes(snap)
  assert_eq(reloaded.search([0.98, 0.05, 0.0, 0.0], 2), hits)
}
```

## CLI Demo, Benchmarks & NumPy Differential Verification

```bash
moon check --deny-warn
moon test --target all
moon run cmd/main -- demo
python3 scripts/diff_test_numpy.py
```

## References & Compliance

- Yu. A. Malkov & D. A. Yashunin, *"Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs"*, IEEE TPAMI 2018 (`arXiv:1603.09320`).
- Original pure-MoonBit implementation (`Apache-2.0`). No third-party source code was copied.
