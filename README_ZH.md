# moon_hnsw

**纯 MoonBit 实现的 HNSW 近似最近邻向量检索引擎（支持 SQ8 / 1-bit 二值量化、元数据过滤检索、软删除与 `MHNSW1` 二进制快照持久化）。**

`moon_hnsw` 严格按照 Malkov & Yashunin (2018) 论文实现多层近邻导航小世界图（含 Algorithm 4 多样性启发式剪枝 `SELECT-NEIGHBORS-HEURISTIC`），核心包**零第三方依赖**，完整通过 `wasm` / `wasm-gc` / `js` / `native` 四后端零警告测试，并通过与 Python `numpy` 精确暴力检索的差分验证（1,000 × 64 维聚类向量，Cosine / L2 / DotProduct 三度量均达到 **Recall@10 ≥ 0.96** 且距离误差 `< 1e-10`）。

## 核心特性

1. **完整 HNSW 算法**：`Cosine` / `L2` / `DotProduct`、基于 generation-stamp 的 O(1) 零分配访问标记、跨平台确定性 `SplitMix64` 层级采样、启发式多样性剪枝。
2. **向量数据库实用能力**：每个向量附带 UTF-8 键值元数据、图桥接感知过滤检索（`search_with_filter` 穿过不匹配与软删除节点避免图断链）、`delete` / `upsert`、全路径边界校验的 `MHNSW1` 二进制索引快照读写。
3. **内置压缩量化**：SQ8 非对称标量量化（8× 压缩）与 1-bit 符号二值量化（64× 压缩 + SWAR popcount 汉明初筛 + 精排）。

## 快速验证

```bash
moon check --deny-warn
moon test --target all
moon run cmd/main -- demo
python3 scripts/diff_test_numpy.py
```

## 开源许可

Apache-2.0，纯原创 MoonBit 代码。
