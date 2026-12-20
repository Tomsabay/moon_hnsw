name = "tomsabay/moon_hnsw"

version = "0.1.0"

readme = "README.mbt.md"

repository = "https://github.com/Tomsabay/moon_hnsw"

license = "Apache-2.0"

keywords = [
  "hnsw",
  "vector-search",
  "ann",
  "vector-database",
  "quantization",
  "rag",
  "embeddings",
  "wasm",
]

preferred_target = "wasm"

description = "Pure-MoonBit HNSW approximate nearest-neighbor vector search engine with SQ8 & 1-bit binary quantization, metadata filtering, and binary snapshot persistence."

import {
  "moonbitlang/x@0.5.10",
}
