///|
fn make_clustered_vec(
  seed0 : Int32,
  dim : Int32,
  cluster : Int32,
) -> Array[Double] {
  let out : Array[Double] = Array(capacity=dim)
  let mut s = (seed0 * 1103515245 + 12345) & 0x7FFFFFFF
  for d = 0; d < dim; d = d + 1 {
    s = (s * 1103515245 + 12345) & 0x7FFFFFFF
    let noise = (s.to_double() / 2147483647.0 - 0.5) * 0.4
    let center = if d % 6 == cluster % 6 { 1.5 } else { -0.25 }
    out.push(center + noise)
  }
  out
}

///|
test "HNSW achieves >= 0.95 Recall@10 vs exact brute-force across Cosine, L2 & DotProduct" {
  let metrics = [
    @moon_hnsw.Metric::Cosine,
    @moon_hnsw.Metric::L2,
    @moon_hnsw.Metric::DotProduct,
  ]
  let dim = 24
  let n = 240
  for metric in metrics {
    let cfg = @moon_hnsw.HnswConfig::new(
      dim,
      metric~,
      m=16,
      ef_construction=100,
      ef_search=64,
      seed=123UL,
    )
    let idx = @moon_hnsw.HnswIndex::new(cfg)
    let corpus : Array[(Int32, Array[Double])] = Array(capacity=n)
    for i = 0; i < n; i = i + 1 {
      let v = make_clustered_vec(i + 1, dim, i % 6)
      corpus.push((i, v))
      idx.insert(i, v)
    }
    assert_eq(idx.len(), n)
    let mut recall_sum = 0.0
    let n_q = 20
    for q = 0; q < n_q; q = q + 1 {
      let qv = make_clustered_vec(50000 + q, dim, q % 6)
      let approx = idx.search(qv, 10)
      let truth = @moon_hnsw.exact_knn_search(metric, corpus, qv, 10)
      recall_sum += @moon_hnsw.recall_at_k(approx, truth)
    }
    let avg_recall = recall_sum / n_q.to_double()
    assert_true(avg_recall >= 0.95)
  }
}

///|
test "metadata filtered search, soft delete tombstones & upsert semantics" {
  let cfg = @moon_hnsw.HnswConfig::new(
    16,
    metric=@moon_hnsw.Metric::Cosine,
    m=8,
    ef_construction=64,
    ef_search=48,
  )
  let idx = @moon_hnsw.HnswIndex::new(cfg)
  for i = 0; i < 80; i = i + 1 {
    let v = make_clustered_vec(i + 10, 16, i % 4)
    let tenant = if i % 4 == 0 { "acme" } else { "globex" }
    idx.insert(i, v, meta=[("tenant", tenant), ("lang", "zh")])
  }
  // Filtered search must return ONLY tenant == "acme"
  let q = make_clustered_vec(999, 16, 0)
  let acme_hits = idx.search_with_filter(q, 5, fn(_id, meta) {
    for kv in meta {
      if kv.0 == "tenant" && kv.1 == "acme" {
        return true
      }
    }
    false
  })
  assert_eq(acme_hits.length(), 5)
  for h in acme_hits {
    assert_eq(h.id() % 4, 0)
  }

  // Soft delete top hit & verify it vanishes from search while graph stays healthy
  let top_id = acme_hits[0].id()
  assert_true(idx.delete(top_id))
  assert_true(!idx.contains(top_id))
  assert_eq(idx.len(), 79)
  let after_del = idx.search(q, 5)
  for h in after_del {
    assert_true(h.id() != top_id)
  }

  // Upsert re-inserts the same ID cleanly with updated vector & metadata
  idx.upsert(top_id, q, meta=[("tenant", "acme"), ("updated", "true")])
  assert_true(idx.contains(top_id))
  assert_eq(idx.len(), 80)
  let after_upsert = idx.search(q, 1)
  assert_eq(after_upsert[0].id(), top_id)
  assert_true(after_upsert[0].distance() < 1.0e-9)
}

///|
test "MHNSW1 binary snapshot round-trip & malformed binary rejection" {
  let cfg = @moon_hnsw.HnswConfig::new(
    12,
    metric=@moon_hnsw.Metric::L2,
    m=8,
    ef_construction=48,
    ef_search=32,
    seed=777UL,
  )
  let idx = @moon_hnsw.HnswIndex::new(cfg)
  for i = 0; i < 60; i = i + 1 {
    idx.insert(i, make_clustered_vec(i + 1, 12, i % 4), meta=[
      ("label", "文档-\{i}"),
    ])
  }
  assert_true(idx.delete(5))
  assert_true(idx.delete(17))

  let bytes = idx.to_bytes()
  let restored = @moon_hnsw.HnswIndex::from_bytes(bytes)
  assert_eq(restored.len(), idx.len())
  assert_eq(restored.stats(), idx.stats())
  assert_true(!restored.contains(5))
  assert_true(!restored.contains(17))
  assert_eq(restored.get_metadata(3), Some([("label", "文档-3")]))

  let q = make_clustered_vec(12345, 12, 2)
  assert_eq(idx.search(q, 8), restored.search(q, 8))

  // Malformed magic & truncated payload must raise HnswError::InvalidBinary
  let bad_magic = try {
    let _ = @moon_hnsw.HnswIndex::from_bytes(
      b"BADMAGIC000000000000000000000000000000000000000000000000000000000000",
    )
    false
  } catch {
    @moon_hnsw.HnswError::InvalidBinary(_) => true
    _ => false
  }
  assert_true(bad_magic)
}

///|
test "SQ8 asymmetric scalar quantization & 1-bit binary quantization + rerank" {
  let dim = 64
  let n = 120
  let raw : Array[Array[Double]] = []
  let ids : Array[Int32] = []
  let corpus : Array[(Int32, Array[Double])] = []
  for i = 0; i < n; i = i + 1 {
    let v = make_clustered_vec(i + 1, dim, i % 6)
    raw.push(v)
    ids.push(i)
    corpus.push((i, v))
  }
  // SQ8 8x compression round-trip accuracy
  let sq8 = @moon_hnsw.Sq8Quantizer::fit(dim, raw)
  let c0 = sq8.encode(raw[0])
  assert_eq(c0.length(), dim)
  let dec0 = sq8.decode(c0)
  for d = 0; d < dim; d = d + 1 {
    let err = (raw[0][d] - dec0[d]).abs()
    assert_true(err < 0.02)
  }
  let approx_l2 = sq8.asymmetric_l2(raw[1], c0)
  let exact_l2 = @moon_hnsw.vector_distance_raw(
    @moon_hnsw.Metric::L2,
    @moon_hnsw.to_fixed_vec(raw[1]),
    @moon_hnsw.to_fixed_vec(raw[0]),
  )
  assert_true((approx_l2 - exact_l2).abs() / (exact_l2 + 1.0) < 0.05)

  // 1-bit Binary Quantization + exact rerank Recall@10 >= 0.90
  let codes : Array[@moon_hnsw.BinaryCode] = []
  for v in raw {
    codes.push(@moon_hnsw.binary_quantize(v))
  }
  let q = make_clustered_vec(88888, dim, 2)
  let b_hits = @moon_hnsw.binary_rerank_search(
    @moon_hnsw.Metric::Cosine,
    ids,
    codes,
    raw,
    q,
    10,
    oversample=5,
  )
  let truth = @moon_hnsw.exact_knn_search(
    @moon_hnsw.Metric::Cosine,
    corpus,
    q,
    10,
  )
  assert_true(@moon_hnsw.recall_at_k(b_hits, truth) >= 0.90)
}

///|
test "config validation & duplicate/dimension errors fail cleanly" {
  let bad_cfg = try {
    let _ = @moon_hnsw.HnswConfig::new(0)
    false
  } catch {
    @moon_hnsw.HnswError::InvalidConfig(_) => true
    _ => false
  }
  assert_true(bad_cfg)

  let cfg = @moon_hnsw.HnswConfig::new(4)
  let idx = @moon_hnsw.HnswIndex::new(cfg)
  idx.insert(1, [1.0, 0.0, 0.0, 0.0])

  let dup = try {
    idx.insert(1, [0.0, 1.0, 0.0, 0.0])
    false
  } catch {
    @moon_hnsw.HnswError::DuplicateId(_) => true
    _ => false
  }
  assert_true(dup)

  let dim_err = try {
    idx.insert(2, [1.0, 2.0])
    false
  } catch {
    @moon_hnsw.HnswError::DimensionMismatch(_) => true
    _ => false
  }
  assert_true(dim_err)
}
