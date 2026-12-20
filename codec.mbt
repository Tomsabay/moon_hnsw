///|
/// Deterministic binary snapshot codec (`MHNSW1`) for `HnswIndex` persistence.
/// Serializes full config, entry point, max layer, vectors, soft-delete tombstones,
/// key-value metadata, and all multi-layer adjacency lists with strict bounds checks.

///|
fn read_i32_le(buf : Bytes, pos : Int32) -> Int32 raise HnswError {
  if pos < 0 || pos + 4 > buf.length() {
    raise HnswError::InvalidBinary("Truncated i32 at offset \{pos}")
  }
  buf[pos].to_int() |
  (buf[pos + 1].to_int() << 8) |
  (buf[pos + 2].to_int() << 16) |
  (buf[pos + 3].to_int() << 24)
}

///|
fn read_i64_le(buf : Bytes, pos : Int32) -> Int64 raise HnswError {
  if pos < 0 || pos + 8 > buf.length() {
    raise HnswError::InvalidBinary("Truncated i64 at offset \{pos}")
  }
  let mut acc = 0L
  for i = 0; i < 8; i = i + 1 {
    acc = acc | (buf[pos + i].to_int64() << (i * 8))
  }
  acc
}

///|
fn read_f64_le(buf : Bytes, pos : Int32) -> Double raise HnswError {
  read_i64_le(buf, pos).reinterpret_as_double()
}

///|
fn write_str(out : Buffer, s : String) -> Unit {
  let b = @utf8.encode(s)
  out.write_int_le(b.length())
  out.write_bytesview(b[:])
}

///|
fn read_str(buf : Bytes, pos : Int32) -> (String, Int32) raise HnswError {
  let len = read_i32_le(buf, pos)
  let start = pos + 4
  if len < 0 || start + len > buf.length() {
    raise HnswError::InvalidBinary(
      "String length \{len} out of bounds at \{pos}",
    )
  }
  let s = @utf8.decode(buf[start:start + len]) catch {
    _ => raise HnswError::InvalidBinary("Malformed UTF-8 string at \{pos}")
  }
  (s, start + len)
}

///|
/// Serialize the entire `HnswIndex` graph snapshot into `MHNSW1` binary format.
pub fn HnswIndex::to_bytes(self : HnswIndex) -> Bytes {
  let out = Buffer(capacity=1024)
  out.write_bytesview(b"MHNSW1\x00\x01"[:]) // 6-byte magic + 2-byte format version (1)
  out.write_int_le(self.config.dim)
  out.write_int_le(self.config.metric.code())
  out.write_int_le(self.config.m)
  out.write_int_le(self.config.m_max0)
  out.write_int_le(self.config.ef_construction)
  out.write_int_le(self.config.ef_search)
  out.write_byte(if self.config.use_heuristic { b'\x01' } else { b'\x00' })
  out.write_int64_le(self.config.seed.reinterpret_as_int64())
  out.write_int64_le(self.rng.state.reinterpret_as_int64())
  out.write_int_le(self.entry_point)
  out.write_int_le(self.max_layer)
  out.write_int_le(self.nodes.length())

  for node in self.nodes {
    out.write_int_le(node.ext_id)
    out.write_byte(if node.deleted { b'\x01' } else { b'\x00' })
    out.write_int_le(node.level)
    for d = 0; d < self.config.dim; d = d + 1 {
      out.write_double_le(node.vector[d])
    }
    out.write_int_le(node.neighbors.length())
    for layer_nbrs in node.neighbors {
      out.write_int_le(layer_nbrs.length())
      for nb in layer_nbrs {
        out.write_int_le(nb)
      }
    }
    out.write_int_le(node.meta.length())
    for kv in node.meta {
      write_str(out, kv.0)
      write_str(out, kv.1)
    }
  }
  out.to_bytes()
}

///|
/// Restore an `HnswIndex` from a `MHNSW1` binary snapshot with strict structural validation.
pub fn HnswIndex::from_bytes(buf : Bytes) -> HnswIndex raise HnswError {
  if buf.length() < 61 {
    raise HnswError::InvalidBinary(
      "MHNSW1 buffer too short (\{buf.length()} bytes)",
    )
  }
  let magic = b"MHNSW1\x00\x01"
  for i = 0; i < 8; i = i + 1 {
    if buf[i] != magic[i] {
      raise HnswError::InvalidBinary("Invalid MHNSW1 magic or version header")
    }
  }
  let mut pos = 8
  let dim = read_i32_le(buf, pos)
  pos += 4
  let metric = metric_from_code(read_i32_le(buf, pos))
  pos += 4
  let m = read_i32_le(buf, pos)
  pos += 4
  let m_max0 = read_i32_le(buf, pos)
  pos += 4
  let ef_construction = read_i32_le(buf, pos)
  pos += 4
  let ef_search = read_i32_le(buf, pos)
  pos += 4
  let use_heuristic = buf[pos].to_int() != 0
  pos += 1
  let seed = read_i64_le(buf, pos).reinterpret_as_uint64()
  pos += 8
  let rng_state = read_i64_le(buf, pos).reinterpret_as_uint64()
  pos += 8
  let entry_point = read_i32_le(buf, pos)
  pos += 4
  let max_layer = read_i32_le(buf, pos)
  pos += 4
  let n_nodes = read_i32_le(buf, pos)
  pos += 4

  let cfg = HnswConfig::new(
    dim,
    metric~,
    m~,
    ef_construction~,
    ef_search~,
    use_heuristic~,
    seed~,
  )
  let config : HnswConfig = { ..cfg, m_max0, }
  if n_nodes < 0 {
    raise HnswError::InvalidBinary("Negative node count: \{n_nodes}")
  }
  let nodes : Array[HnswNode] = Array(capacity=n_nodes)
  let id_to_node : @hashmap.HashMap[Int32, Int32] = @hashmap.HashMap([])
  let mut active_count = 0

  for i = 0; i < n_nodes; i = i + 1 {
    let ext_id = read_i32_le(buf, pos)
    pos += 4
    if pos >= buf.length() {
      raise HnswError::InvalidBinary("Truncated node deleted flag")
    }
    let deleted = buf[pos].to_int() != 0
    pos += 1
    let level = read_i32_le(buf, pos)
    pos += 4
    let vector = FixedArray::make(dim, 0.0)
    for d = 0; d < dim; d = d + 1 {
      vector[d] = read_f64_le(buf, pos)
      pos += 8
    }
    let n_layers = read_i32_le(buf, pos)
    pos += 4
    if n_layers < 0 || n_layers > 64 {
      raise HnswError::InvalidBinary("Invalid layer count \{n_layers}")
    }
    let neighbors : Array[Array[Int32]] = Array(capacity=n_layers)
    for _l = 0; _l < n_layers; _l = _l + 1 {
      let deg = read_i32_le(buf, pos)
      pos += 4
      if deg < 0 || deg > n_nodes {
        raise HnswError::InvalidBinary("Invalid neighbor degree \{deg}")
      }
      let layer_nbrs : Array[Int32] = Array(capacity=deg)
      for _k = 0; _k < deg; _k = _k + 1 {
        let nb = read_i32_le(buf, pos)
        pos += 4
        if nb < 0 || nb >= n_nodes {
          raise HnswError::InvalidBinary("Neighbor index \{nb} out of bounds")
        }
        layer_nbrs.push(nb)
      }
      neighbors.push(layer_nbrs)
    }
    let n_meta = read_i32_le(buf, pos)
    pos += 4
    if n_meta < 0 || n_meta > 1024 {
      raise HnswError::InvalidBinary("Invalid metadata count \{n_meta}")
    }
    let meta : Array[(String, String)] = Array(capacity=n_meta)
    for _m = 0; _m < n_meta; _m = _m + 1 {
      let (k, p1) = read_str(buf, pos)
      let (v, p2) = read_str(buf, p1)
      pos = p2
      meta.push((k, v))
    }
    nodes.push({ ext_id, vector, deleted, level, neighbors, meta, })
    if !deleted {
      id_to_node.set(ext_id, i)
      active_count += 1
    }
  }
  if entry_point >= n_nodes || (n_nodes > 0 && entry_point < 0) {
    raise HnswError::InvalidBinary("Invalid entry_point \{entry_point}")
  }
  let idx = HnswIndex::new(config)
  idx.rng.state = rng_state
  for node in nodes {
    idx.nodes.push(node)
    idx.visited_marks.push(0)
  }
  id_to_node.each(fn(k, v) { idx.id_to_node.set(k, v) })
  idx.entry_point = entry_point
  idx.max_layer = max_layer
  idx.active_count = active_count
  idx
}
