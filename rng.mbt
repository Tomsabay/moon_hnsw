///|
/// Deterministic SplitMix64 PRNG for cross-target reproducible HNSW layer assignment.
priv struct SplitMix64 {
  mut state : UInt64
}

///|
fn SplitMix64::new(seed : UInt64) -> SplitMix64 {
  { state: if seed == 0UL { 0x9E3779B97F4A7C15UL } else { seed }, }
}

///|
fn SplitMix64::next_u64(self : SplitMix64) -> UInt64 {
  self.state = self.state + 0x9E3779B97F4A7C15UL
  let mut z = self.state
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL
  z ^ (z >> 31)
}

///|
/// Uniform float in `(0, 1]` (never returns 0.0 so `ln(u)` is always finite).
fn SplitMix64::next_unit_open(self : SplitMix64) -> Double {
  let bits = (self.next_u64() >> 11) + 1UL
  // 2^53 = 9007199254740992.0
  bits.to_double() / 9007199254740992.0
}

///|
/// Sample HNSW insertion level `floor(-ln(u) * ml)` per Malkov & Yashunin (2018).
fn SplitMix64::sample_level(self : SplitMix64, ml : Double) -> Int32 {
  let u = self.next_unit_open()
  let lvl = @math.floor(-@math.ln(u) * ml).to_int()
  if lvl < 0 {
    0
  } else if lvl > 32 {
    32
  } else {
    lvl
  }
}
