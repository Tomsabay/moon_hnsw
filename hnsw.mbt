///|
/// Configuration for `HnswIndex` following Malkov & Yashunin (2018).
#derive(Debug, Eq)
pub struct HnswConfig {
  dim : Int32
  metric : Metric
  m : Int32
  m_max0 : Int32
  ef_construction : Int32
  ef_search : Int32
  use_heuristic : Bool
  seed : UInt64
}

///|
/// Create a validated `HnswConfig`.
pub fn HnswConfig::new(
  dim : Int32,
  metric~ : Metric = Metric::Cosine,
  m~ : Int32 = 16,
  ef_construction~ : Int32 = 128,
  ef_search~ : Int32 = 64,
  use_heuristic~ : Bool = true,
  seed~ : UInt64 = 42UL,
) -> HnswConfig raise HnswError {
  if dim <= 0 {
    raise HnswError::InvalidConfig("dim must be > 0, got \{dim}")
  }
  if m < 2 || m > 128 {
    raise HnswError::InvalidConfig("m must be in [2, 128], got \{m}")
  }
  if ef_construction < m {
    raise HnswError::InvalidConfig(
      "ef_construction (\{ef_construction}) must be >= m (\{m})",
    )
  }
  if ef_search < 1 {
    raise HnswError::InvalidConfig("ef_search must be >= 1")
  }
  {
    dim,
    metric,
    m,
    m_max0: m * 2,
    ef_construction,
    ef_search,
    use_heuristic,
    seed,
  }
}

///|
/// Graph topology summary returned by `HnswIndex::stats`.
#derive(Debug, Eq)
pub struct HnswStats {
  total_nodes : Int32
  active_nodes : Int32
  deleted_nodes : Int32
  max_layer : Int32
  dim : Int32
  avg_degree_layer0 : Double
}

///|
/// Internal node storage inside the HNSW multi-layer proximity graph.
priv struct HnswNode {
  ext_id : Int32
  vector : FixedArray[Double]
  mut deleted : Bool
  level : Int32
  /// `neighbors[layer]` stores internal node indices connected at `layer`.
  neighbors : Array[Array[Int32]]
  meta : Array[(String, String)]
}

///|
/// Pure-MoonBit Hierarchical Navigable Small World (HNSW) vector search index.
pub struct HnswIndex {
  priv config : HnswConfig
  priv ml : Double
  priv rng : SplitMix64
  priv nodes : Array[HnswNode]
  priv id_to_node : @hashmap.HashMap[Int32, Int32]
  priv mut entry_point : Int32
  priv mut max_layer : Int32
  priv mut active_count : Int32
  /// Generation-stamped visited array for O(1) visited checks without reallocating/clearing.
  priv visited_marks : Array[Int32]
  priv mut visit_gen : Int32
}

///|
/// Construct a new empty `HnswIndex`.
pub fn HnswIndex::new(config : HnswConfig) -> HnswIndex {
  let ml = 1.0 / @math.ln(config.m.to_double())
  {
    config,
    ml,
    rng: SplitMix64::new(config.seed),
    nodes: [],
    id_to_node: @hashmap.HashMap([]),
    entry_point: -1,
    max_layer: -1,
    active_count: 0,
    visited_marks: [],
    visit_gen: 0,
  }
}

///|
pub fn HnswIndex::config(self : HnswIndex) -> HnswConfig {
  self.config
}

///|
/// Number of active (non-deleted) vectors in the index.
pub fn HnswIndex::len(self : HnswIndex) -> Int32 {
  self.active_count
}

///|
/// Return `true` if `id` exists and is not soft-deleted.
pub fn HnswIndex::contains(self : HnswIndex, id : Int32) -> Bool {
  match self.id_to_node.get(id) {
    Some(idx) => !self.nodes[idx].deleted
    None => false
  }
}

///|
/// Retrieve metadata key-value pairs for `id`, or `None` if absent/deleted.
pub fn HnswIndex::get_metadata(
  self : HnswIndex,
  id : Int32,
) -> Array[(String, String)]? {
  match self.id_to_node.get(id) {
    Some(idx) =>
      if self.nodes[idx].deleted {
        None
      } else {
        Some(self.nodes[idx].meta)
      }
    None => None
  }
}

///|
/// Inspect graph statistics.
pub fn HnswIndex::stats(self : HnswIndex) -> HnswStats {
  let total = self.nodes.length()
  let mut deg_sum = 0
  for node in self.nodes {
    if !node.neighbors.is_empty() {
      deg_sum += node.neighbors[0].length()
    }
  }
  let avg_deg = if total > 0 {
    deg_sum.to_double() / total.to_double()
  } else {
    0.0
  }
  {
    total_nodes: total,
    active_nodes: self.active_count,
    deleted_nodes: total - self.active_count,
    max_layer: self.max_layer,
    dim: self.config.dim,
    avg_degree_layer0: avg_deg,
  }
}

///|
fn HnswIndex::prepare_vec(
  self : HnswIndex,
  vec : Array[Double],
) -> FixedArray[Double] raise HnswError {
  if vec.length() != self.config.dim {
    raise HnswError::DimensionMismatch(
      "Expected vector dim \{self.config.dim}, got \{vec.length()}",
    )
  }
  let f = to_fixed_vec(vec)
  match self.config.metric {
    Cosine => normalize_vector(f)
    _ => f
  }
}

///|
fn HnswIndex::dist_to_node(
  self : HnswIndex,
  q : FixedArray[Double],
  node_idx : Int32,
) -> Double {
  vector_distance_prepared(self.config.metric, q, self.nodes[node_idx].vector)
}

///|
fn HnswIndex::next_visit_token(self : HnswIndex) -> Int32 {
  self.visit_gen += 1
  if self.visit_gen <= 0 {
    self.visit_gen = 1
    for i = 0; i < self.visited_marks.length(); i = i + 1 {
      self.visited_marks[i] = 0
    }
  }
  let needed = self.nodes.length()
  while self.visited_marks.length() < needed {
    self.visited_marks.push(0)
  }
  self.visit_gen
}

///|
/// Greedy descent on a single upper layer `layer` (ef = 1) to locate closest entry point.
fn HnswIndex::greedy_search_layer(
  self : HnswIndex,
  query : FixedArray[Double],
  start_node : Int32,
  layer : Int32,
) -> (Int32, Double) {
  let mut cur = start_node
  let mut cur_dist = self.dist_to_node(query, cur)
  let mut improved = true
  while improved {
    improved = false
    let nbrs = self.nodes[cur].neighbors[layer]
    for nb in nbrs {
      let d = self.dist_to_node(query, nb)
      if d < cur_dist {
        cur = nb
        cur_dist = d
        improved = true
      }
    }
  }
  (cur, cur_dist)
}

///|
/// Algorithm 2 (`SEARCH-LAYER`): beam search at `layer` returning up to `ef` closest candidates sorted ascending.
fn HnswIndex::search_layer(
  self : HnswIndex,
  query : FixedArray[Double],
  entry : Int32,
  ef : Int32,
  layer : Int32,
) -> Array[Candidate] {
  let token = self.next_visit_token()
  self.visited_marks[entry] = token
  let entry_dist = self.dist_to_node(query, entry)
  let candidates = MinHeap::new(capacity=ef * 2)
  let best = MaxHeap::new(capacity=ef + 1)
  candidates.push({ node: entry, dist: entry_dist, })
  best.push({ node: entry, dist: entry_dist, })

  while !candidates.is_empty() {
    let cur = match candidates.pop() {
      Some(c) => c
      None => break
    }
    let worst_dist = match best.peek() {
      Some(w) => w.dist
      None => 1.0e308
    }
    if cur.dist > worst_dist && best.length() >= ef {
      break
    }
    let nbrs = self.nodes[cur.node].neighbors[layer]
    for nb in nbrs {
      if self.visited_marks[nb] == token {
        continue
      }
      self.visited_marks[nb] = token
      let d = self.dist_to_node(query, nb)
      let cur_worst = match best.peek() {
        Some(w) => w.dist
        None => 1.0e308
      }
      if best.length() < ef || d < cur_worst {
        candidates.push({ node: nb, dist: d, })
        best.push({ node: nb, dist: d, })
        if best.length() > ef {
          let _ = best.pop()
        }
      }
    }
  }
  best.into_sorted_asc()
}

///|
/// Algorithm 4 (`SELECT-NEIGHBORS-HEURISTIC`): diversity-preserving neighbor selection
/// (prevents graph disconnection on clustered embeddings, with keep-pruned fallback).
fn HnswIndex::select_neighbors(
  self : HnswIndex,
  candidates_asc : Array[Candidate],
  max_m : Int32,
) -> Array[Int32] {
  if !self.config.use_heuristic || candidates_asc.length() <= max_m {
    let n = if candidates_asc.length() < max_m {
      candidates_asc.length()
    } else {
      max_m
    }
    let out : Array[Int32] = Array(capacity=n)
    for i = 0; i < n; i = i + 1 {
      out.push(candidates_asc[i].node)
    }
    return out
  }
  let selected : Array[Candidate] = Array(capacity=max_m)
  let discarded : Array[Candidate] = []
  for cand in candidates_asc {
    if selected.length() >= max_m {
      break
    }
    let mut good = true
    let c_vec = self.nodes[cand.node].vector
    for sel in selected {
      let inter_dist = vector_distance_prepared(
        self.config.metric,
        c_vec,
        self.nodes[sel.node].vector,
      )
      if inter_dist < cand.dist {
        good = false
        break
      }
    }
    if good {
      selected.push(cand)
    } else {
      discarded.push(cand)
    }
  }
  // Keep pruned connections (extendCandidates=false, keepPrunedConnections=true) so degree stays healthy
  for d in discarded {
    if selected.length() >= max_m {
      break
    }
    selected.push(d)
  }
  let out : Array[Int32] = Array(capacity=selected.length())
  for s in selected {
    out.push(s.node)
  }
  out
}

///|
/// Insert a vector with external `id` and optional metadata. Raises `DuplicateId` if `id` is already active.
pub fn HnswIndex::insert(
  self : HnswIndex,
  id : Int32,
  vector : Array[Double],
  meta~ : Array[(String, String)] = [],
) -> Unit raise HnswError {
  if self.contains(id) {
    raise HnswError::DuplicateId("Vector id \{id} already exists in index")
  }
  let prep = self.prepare_vec(vector)
  let level = self.rng.sample_level(self.ml)
  let neighbors : Array[Array[Int32]] = Array(capacity=level + 1)
  for _l = 0; _l <= level; _l = _l + 1 {
    neighbors.push([])
  }
  let new_idx = self.nodes.length()
  self.nodes.push({
    ext_id: id,
    vector: prep,
    deleted: false,
    level,
    neighbors,
    meta,
  })
  self.id_to_node.set(id, new_idx)
  self.active_count += 1
  self.visited_marks.push(0)

  if self.entry_point < 0 {
    self.entry_point = new_idx
    self.max_layer = level
    return
  }

  let mut cur_ep = self.entry_point
  let cur_max = self.max_layer
  // Phase 1: greedy descent from top layer down to `level + 1`
  let mut l = cur_max
  while l > level {
    let (next_ep, _) = self.greedy_search_layer(prep, cur_ep, l)
    cur_ep = next_ep
    l -= 1
  }

  // Phase 2: beam search & bidirectional linking on layers `min(level, cur_max) .. 0`
  let top_connect = if level < cur_max { level } else { cur_max }
  let mut layer = top_connect
  while layer >= 0 {
    let cands = self.search_layer(
      prep,
      cur_ep,
      self.config.ef_construction,
      layer,
    )
    if !cands.is_empty() {
      cur_ep = cands[0].node
    }
    let m_limit = if layer == 0 { self.config.m_max0 } else { self.config.m }
    let chosen = self.select_neighbors(cands, m_limit)
    self.nodes[new_idx].neighbors[layer] = chosen

    // Add reverse links & shrink neighbor adjacency if it exceeds `m_limit`
    for nb in chosen {
      let nb_list = self.nodes[nb].neighbors[layer]
      nb_list.push(new_idx)
      if nb_list.length() > m_limit {
        let nb_vec = self.nodes[nb].vector
        let nb_cands : Array[Candidate] = Array(capacity=nb_list.length())
        for other in nb_list {
          nb_cands.push({
            node: other,
            dist: vector_distance_prepared(
              self.config.metric,
              nb_vec,
              self.nodes[other].vector,
            ),
          })
        }
        nb_cands.sort_by(fn(a, b) {
          if a.dist < b.dist {
            -1
          } else if a.dist > b.dist {
            1
          } else {
            a.node.compare(b.node)
          }
        })
        self.nodes[nb].neighbors[layer] = self.select_neighbors(
          nb_cands, m_limit,
        )
      }
    }
    layer -= 1
  }

  if level > self.max_layer {
    self.entry_point = new_idx
    self.max_layer = level
  }
}

///|
/// Soft-delete an active vector by `id` (remains traversable as a routing bridge without appearing in search hits).
pub fn HnswIndex::delete(self : HnswIndex, id : Int32) -> Bool {
  match self.id_to_node.get(id) {
    Some(idx) =>
      if !self.nodes[idx].deleted {
        self.nodes[idx].deleted = true
        self.active_count -= 1
        true
      } else {
        false
      }
    None => false
  }
}

///|
/// Insert or update an existing vector ID (soft-deletes prior version if present).
pub fn HnswIndex::upsert(
  self : HnswIndex,
  id : Int32,
  vector : Array[Double],
  meta~ : Array[(String, String)] = [],
) -> Unit raise HnswError {
  if self.contains(id) {
    let _ = self.delete(id)
  }
  self.insert(id, vector, meta~)
}

///|
/// Algorithm 5 (`K-NN-SEARCH`): find the top-`k` approximate nearest active vectors to `query`.
pub fn HnswIndex::search(
  self : HnswIndex,
  query : Array[Double],
  k : Int32,
  ef~ : Int32? = None,
) -> Array[SearchResult] raise HnswError {
  self.search_with_filter(query, k, fn(_id, _meta) { true }, ef~)
}

///|
/// Filtered k-NN search: traverses full graph (including tombstones & non-matching nodes as bridges)
/// and returns up to `k` closest active vectors satisfying `predicate(id, metadata)`.
pub fn HnswIndex::search_with_filter(
  self : HnswIndex,
  query : Array[Double],
  k : Int32,
  predicate : (Int32, Array[(String, String)]) -> Bool,
  ef~ : Int32? = None,
) -> Array[SearchResult] raise HnswError {
  if k <= 0 || self.entry_point < 0 || self.active_count == 0 {
    return []
  }
  let q_prep = self.prepare_vec(query)
  let base_ef = match ef {
    Some(v) => if v > k { v } else { k }
    None => if self.config.ef_search > k { self.config.ef_search } else { k }
  }

  let mut cur_ep = self.entry_point
  let mut l = self.max_layer
  while l > 0 {
    let (next_ep, _) = self.greedy_search_layer(q_prep, cur_ep, l)
    cur_ep = next_ep
    l -= 1
  }

  // Layer 0 filtered beam search: `candidates` explores full graph while `results` keeps only matching active nodes
  let token = self.next_visit_token()
  self.visited_marks[cur_ep] = token
  let ep_dist = self.dist_to_node(q_prep, cur_ep)
  let candidates = MinHeap::new(capacity=base_ef * 2)
  let results = MaxHeap::new(capacity=base_ef + 1)
  candidates.push({ node: cur_ep, dist: ep_dist, })
  let ep_node = self.nodes[cur_ep]
  if !ep_node.deleted && predicate(ep_node.ext_id, ep_node.meta) {
    results.push({ node: cur_ep, dist: ep_dist, })
  }

  while !candidates.is_empty() {
    let cur = match candidates.pop() {
      Some(c) => c
      None => break
    }
    if results.length() >= base_ef {
      match results.peek() {
        Some(w) => if cur.dist > w.dist { break }
        None => ()
      }
    }
    let nbrs = self.nodes[cur.node].neighbors[0]
    for nb in nbrs {
      if self.visited_marks[nb] == token {
        continue
      }
      self.visited_marks[nb] = token
      let d = self.dist_to_node(q_prep, nb)
      let should_expand = if results.length() < base_ef {
        true
      } else {
        match results.peek() {
          Some(w) => d < w.dist
          None => true
        }
      }
      if should_expand {
        candidates.push({ node: nb, dist: d, })
        let n_obj = self.nodes[nb]
        if !n_obj.deleted && predicate(n_obj.ext_id, n_obj.meta) {
          results.push({ node: nb, dist: d, })
          if results.length() > base_ef {
            let _ = results.pop()
          }
        }
      }
    }
  }

  let sorted = results.into_sorted_asc()
  let out_n = if k < sorted.length() { k } else { sorted.length() }
  let out : Array[SearchResult] = Array(capacity=out_n)
  for i = 0; i < out_n; i = i + 1 {
    let c = sorted[i]
    out.push({ id: self.nodes[c.node].ext_id, distance: c.dist, })
  }
  out
}
