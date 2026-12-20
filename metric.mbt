///|
/// Supported vector similarity / distance metrics.
/// All metrics are mapped to a minimization distance (smaller = closer).
#derive(Debug, Eq)
pub(all) enum Metric {
  /// Cosine distance: `1.0 - (a · b) / (||a|| * ||b||)` in `[0, 2]`.
  Cosine
  /// Squared Euclidean distance: `sum((a_i - b_i)^2)`.
  L2
  /// Negative inner product: `-(a · b)`.
  DotProduct
}

///|
pub fn Metric::code(self : Metric) -> Int32 {
  match self {
    Cosine => 0
    L2 => 1
    DotProduct => 2
  }
}

///|
pub fn metric_from_code(code : Int32) -> Metric raise HnswError {
  match code {
    0 => Metric::Cosine
    1 => Metric::L2
    2 => Metric::DotProduct
    _ => raise HnswError::InvalidBinary("Unknown metric code: \{code}")
  }
}

///|
/// Compute the Euclidean (L2) norm of a vector.
pub fn l2_norm(v : FixedArray[Double]) -> Double {
  let mut sum = 0.0
  for i = 0; i < v.length(); i = i + 1 {
    let x = v[i]
    sum += x * x
  }
  sum.sqrt()
}

///|
/// Return a unit-normalized copy of `v` (returns zero vector if norm is 0).
pub fn normalize_vector(v : FixedArray[Double]) -> FixedArray[Double] {
  let n = v.length()
  let norm = l2_norm(v)
  let out = FixedArray::make(n, 0.0)
  if norm > 0.0 {
    let inv = 1.0 / norm
    for i = 0; i < n; i = i + 1 {
      out[i] = v[i] * inv
    }
  }
  out
}

///|
/// Convert an `Array[Double]` into a compact `FixedArray[Double]`.
pub fn to_fixed_vec(v : Array[Double]) -> FixedArray[Double] {
  let n = v.length()
  let out = FixedArray::make(n, 0.0)
  for i = 0; i < n; i = i + 1 {
    out[i] = v[i]
  }
  out
}

///|
/// Compute minimization distance between two equal-length vectors.
/// Assumes `a` and `b` are already unit-normalized when `metric == Cosine` in internal HNSW storage;
/// use `vector_distance_raw` for arbitrary unnormalized external vectors.
pub fn vector_distance_prepared(
  metric : Metric,
  a : FixedArray[Double],
  b : FixedArray[Double],
) -> Double {
  let n = a.length()
  match metric {
    L2 => {
      let mut sum = 0.0
      for i = 0; i < n; i = i + 1 {
        let d = a[i] - b[i]
        sum += d * d
      }
      sum
    }
    DotProduct => {
      let mut dot = 0.0
      for i = 0; i < n; i = i + 1 {
        dot += a[i] * b[i]
      }
      -dot
    }
    Cosine => {
      let mut dot = 0.0
      for i = 0; i < n; i = i + 1 {
        dot += a[i] * b[i]
      }
      let dist = 1.0 - dot
      if dist < 0.0 && dist > -1.0e-12 {
        0.0
      } else {
        dist
      }
    }
  }
}

///|
/// Compute exact distance between two raw (unnormalized) vectors.
pub fn vector_distance_raw(
  metric : Metric,
  a : FixedArray[Double],
  b : FixedArray[Double],
) -> Double raise HnswError {
  if a.length() != b.length() {
    raise HnswError::DimensionMismatch(
      "Vector length mismatch: \{a.length()} vs \{b.length()}",
    )
  }
  match metric {
    Cosine =>
      vector_distance_prepared(
        Metric::Cosine,
        normalize_vector(a),
        normalize_vector(b),
      )
    _ => vector_distance_prepared(metric, a, b)
  }
}

///|
/// Search hit pairing external `id` with its minimization `distance`.
#derive(Debug, Eq)
pub struct SearchResult {
  id : Int32
  distance : Double
}

///|
pub fn SearchResult::id(self : SearchResult) -> Int32 {
  self.id
}

///|
pub fn SearchResult::distance(self : SearchResult) -> Double {
  self.distance
}

///|
/// Exact brute-force k-NN baseline for ground-truth recall verification.
pub fn exact_knn_search(
  metric : Metric,
  vectors : Array[(Int32, Array[Double])],
  query : Array[Double],
  k : Int32,
) -> Array[SearchResult] raise HnswError {
  if k <= 0 || vectors.is_empty() {
    return []
  }
  let qf = to_fixed_vec(query)
  let q_prep = match metric {
    Cosine => normalize_vector(qf)
    _ => qf
  }
  let scored : Array[SearchResult] = Array(capacity=vectors.length())
  for pair in vectors {
    let vf = to_fixed_vec(pair.1)
    if vf.length() != qf.length() {
      raise HnswError::DimensionMismatch(
        "Vector dim \{vf.length()} != query dim \{qf.length()}",
      )
    }
    let v_prep = match metric {
      Cosine => normalize_vector(vf)
      _ => vf
    }
    scored.push({
      id: pair.0,
      distance: vector_distance_prepared(metric, q_prep, v_prep),
    })
  }
  scored.sort_by(fn(a, b) {
    if a.distance < b.distance {
      -1
    } else if a.distance > b.distance {
      1
    } else {
      a.id.compare(b.id)
    }
  })
  let out_len = if k < scored.length() { k } else { scored.length() }
  let out : Array[SearchResult] = Array(capacity=out_len)
  for i = 0; i < out_len; i = i + 1 {
    out.push(scored[i])
  }
  out
}

///|
/// Compute Recall@k between approximate `approx` results and exact `truth` results.
pub fn recall_at_k(
  approx : Array[SearchResult],
  truth : Array[SearchResult],
) -> Double {
  if truth.is_empty() {
    return 1.0
  }
  let truth_set : @hashmap.HashMap[Int32, Bool] = @hashmap.HashMap([])
  for r in truth {
    truth_set.set(r.id, true)
  }
  let mut hits = 0
  for r in approx {
    if truth_set.contains(r.id) {
      hits += 1
    }
  }
  hits.to_double() / truth.length().to_double()
}
