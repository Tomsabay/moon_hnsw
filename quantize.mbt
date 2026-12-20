///|
/// Vector Quantization Engines:
/// 1. **SQ8 Asymmetric Scalar Quantizer**: 8× memory compression (float64 -> uint8 per dim)
///    with per-dimension affine calibration and fast asymmetric query scoring.
/// 2. **1-Bit Binary Quantizer**: 64× compression (sign bit packed into `UInt64` words)
///    with fast Hamming popcount candidate generation + exact float64 reranking.

///|
/// Per-dimension calibrated 8-bit scalar quantizer (`[min_d, max_d] -> [0, 255]`).
pub struct Sq8Quantizer {
  dim : Int32
  mins : FixedArray[Double]
  scales : FixedArray[Double]
}

///|
/// Fit SQ8 quantization bounds across a corpus of training vectors.
pub fn Sq8Quantizer::fit(
  dim : Int32,
  vectors : Array[Array[Double]],
) -> Sq8Quantizer raise HnswError {
  if dim <= 0 {
    raise HnswError::InvalidConfig("SQ8 dim must be > 0")
  }
  if vectors.is_empty() {
    raise HnswError::InvalidArgument(
      "SQ8 calibration requires at least one vector",
    )
  }
  let mins = FixedArray::make(dim, 0.0)
  let maxs = FixedArray::make(dim, 0.0)
  for d = 0; d < dim; d = d + 1 {
    mins[d] = vectors[0][d]
    maxs[d] = vectors[0][d]
  }
  for v in vectors {
    if v.length() != dim {
      raise HnswError::DimensionMismatch(
        "Vector dim \{v.length()} != expected \{dim}",
      )
    }
    for d = 0; d < dim; d = d + 1 {
      if v[d] < mins[d] {
        mins[d] = v[d]
      }
      if v[d] > maxs[d] {
        maxs[d] = v[d]
      }
    }
  }
  let scales = FixedArray::make(dim, 1.0)
  for d = 0; d < dim; d = d + 1 {
    let span = maxs[d] - mins[d]
    scales[d] = if span > 1.0e-12 { span / 255.0 } else { 1.0 }
  }
  { dim, mins, scales, }
}

///|
/// Quantize a `Double` vector into `dim` bytes (`uint8`).
pub fn Sq8Quantizer::encode(
  self : Sq8Quantizer,
  vec : Array[Double],
) -> Bytes raise HnswError {
  if vec.length() != self.dim {
    raise HnswError::DimensionMismatch(
      "Vector dim \{vec.length()} != quantizer dim \{self.dim}",
    )
  }
  let out = FixedArray::make(self.dim, b'\x00')
  for d = 0; d < self.dim; d = d + 1 {
    let q = ((vec[d] - self.mins[d]) / self.scales[d] + 0.5).to_int()
    let clamped = if q < 0 { 0 } else if q > 255 { 255 } else { q }
    out[d] = clamped.to_byte()
  }
  Bytes::from_array(out[:])
}

///|
/// Reconstruct an approximate `Double` vector from SQ8 codes.
pub fn Sq8Quantizer::decode(
  self : Sq8Quantizer,
  code : Bytes,
) -> FixedArray[Double] raise HnswError {
  if code.length() != self.dim {
    raise HnswError::DimensionMismatch(
      "Code len \{code.length()} != quantizer dim \{self.dim}",
    )
  }
  let out = FixedArray::make(self.dim, 0.0)
  for d = 0; d < self.dim; d = d + 1 {
    out[d] = self.mins[d] + code[d].to_int().to_double() * self.scales[d]
  }
  out
}

///|
/// Asymmetric L2-squared distance between full-precision `query` and SQ8-encoded `code`.
pub fn Sq8Quantizer::asymmetric_l2(
  self : Sq8Quantizer,
  query : Array[Double],
  code : Bytes,
) -> Double raise HnswError {
  if query.length() != self.dim || code.length() != self.dim {
    raise HnswError::DimensionMismatch("SQ8 asymmetric_l2 dimension mismatch")
  }
  let mut sum = 0.0
  for d = 0; d < self.dim; d = d + 1 {
    let recon = self.mins[d] + code[d].to_int().to_double() * self.scales[d]
    let diff = query[d] - recon
    sum += diff * diff
  }
  sum
}

///|
/// Asymmetric negative dot product between full-precision `query` and SQ8-encoded `code`.
pub fn Sq8Quantizer::asymmetric_neg_dot(
  self : Sq8Quantizer,
  query : Array[Double],
  code : Bytes,
) -> Double raise HnswError {
  if query.length() != self.dim || code.length() != self.dim {
    raise HnswError::DimensionMismatch(
      "SQ8 asymmetric_neg_dot dimension mismatch",
    )
  }
  let mut dot = 0.0
  for d = 0; d < self.dim; d = d + 1 {
    let recon = self.mins[d] + code[d].to_int().to_double() * self.scales[d]
    dot += query[d] * recon
  }
  -dot
}

///|
/// 1-bit sign-quantized vector packed into `ceil(dim / 64)` `UInt64` words.
#derive(Debug, Eq)
pub struct BinaryCode {
  dim : Int32
  words : FixedArray[UInt64]
}

///|
/// Encode a vector to 1-bit sign quantization (`v[d] >= threshold -> 1`, else `0`).
pub fn binary_quantize(
  vec : Array[Double],
  threshold~ : Double = 0.0,
) -> BinaryCode {
  let dim = vec.length()
  let n_words = (dim + 63) >> 6
  let words = FixedArray::make(n_words, 0UL)
  for d = 0; d < dim; d = d + 1 {
    if vec[d] >= threshold {
      let w = d >> 6
      words[w] = words[w] | (1UL << (d & 63))
    }
  }
  { dim, words, }
}

///|
/// Fast SWAR popcount for a 64-bit unsigned integer.
fn popcount_u64(x0 : UInt64) -> Int32 {
  let mut x = x0
  x = x - ((x >> 1) & 0x5555555555555555UL)
  x = (x & 0x3333333333333333UL) + ((x >> 2) & 0x3333333333333333UL)
  x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FUL
  ((x * 0x0101010101010101UL) >> 56).to_int()
}

///|
/// Exact Hamming distance between two 1-bit quantized vectors.
pub fn hamming_distance(
  a : BinaryCode,
  b : BinaryCode,
) -> Int32 raise HnswError {
  if a.dim != b.dim {
    raise HnswError::DimensionMismatch(
      "BinaryCode dim mismatch: \{a.dim} vs \{b.dim}",
    )
  }
  let mut total = 0
  for i = 0; i < a.words.length(); i = i + 1 {
    total += popcount_u64(a.words[i] ^ b.words[i])
  }
  total
}

///|
/// Two-stage Binary-Quantized candidate generation + exact float64 reranking (`oversample`× candidates).
pub fn binary_rerank_search(
  metric : Metric,
  ids : Array[Int32],
  codes : Array[BinaryCode],
  raw_vectors : Array[Array[Double]],
  query : Array[Double],
  k : Int32,
  oversample~ : Int32 = 6,
) -> Array[SearchResult] raise HnswError {
  if k <= 0 || ids.is_empty() {
    return []
  }
  let q_code = binary_quantize(query)
  let stage1 : Array[(Int32, Int32)] = Array(capacity=ids.length())
  for i = 0; i < ids.length(); i = i + 1 {
    stage1.push((i, hamming_distance(q_code, codes[i])))
  }
  stage1.sort_by(fn(a, b) {
    if a.1 != b.1 {
      a.1.compare(b.1)
    } else {
      a.0.compare(b.0)
    }
  })
  let cand_n = if k * oversample < stage1.length() {
    k * oversample
  } else {
    stage1.length()
  }
  let qf = to_fixed_vec(query)
  let q_prep = match metric {
    Cosine => normalize_vector(qf)
    _ => qf
  }
  let reranked : Array[SearchResult] = Array(capacity=cand_n)
  for j = 0; j < cand_n; j = j + 1 {
    let idx = stage1[j].0
    let vf = to_fixed_vec(raw_vectors[idx])
    let v_prep = match metric {
      Cosine => normalize_vector(vf)
      _ => vf
    }
    reranked.push({
      id: ids[idx],
      distance: vector_distance_prepared(metric, q_prep, v_prep),
    })
  }
  reranked.sort_by(fn(a, b) {
    if a.distance < b.distance {
      -1
    } else if a.distance > b.distance {
      1
    } else {
      a.id.compare(b.id)
    }
  })
  let out_n = if k < reranked.length() { k } else { reranked.length() }
  let out : Array[SearchResult] = Array(capacity=out_n)
  for i = 0; i < out_n; i = i + 1 {
    out.push(reranked[i])
  }
  out
}
