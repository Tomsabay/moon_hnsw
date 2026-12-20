///|
fn synthetic_vec(seed0 : Int32, dim : Int32, cluster : Int32) -> Array[Double] {
  let out : Array[Double] = Array(capacity=dim)
  let mut s = (seed0 * 1103515245 + 12345) & 0x7FFFFFFF
  for d = 0; d < dim; d = d + 1 {
    s = (s * 1103515245 + 12345) & 0x7FFFFFFF
    let noise = (s.to_double() / 2147483647.0 - 0.5) * 0.35
    let center = if d % 8 == cluster % 8 { 1.2 } else { -0.2 }
    out.push(center + noise)
  }
  out
}

///|
fn run_demo_and_bench(
  n_vecs : Int32,
  dim : Int32,
) -> Unit raise @hnsw.HnswError {
  let cfg = @hnsw.HnswConfig::new(
    dim,
    metric=@hnsw.Metric::Cosine,
    m=16,
    ef_construction=100,
    ef_search=64,
  )
  let idx = @hnsw.HnswIndex::new(cfg)
  let corpus : Array[(Int32, Array[Double])] = Array(capacity=n_vecs)
  let t0 = @env.now()
  for i = 0; i < n_vecs; i = i + 1 {
    let cluster = i % 8
    let v = synthetic_vec(i + 1, dim, cluster)
    corpus.push((i, v))
    idx.insert(i, v, meta=[
      ("cluster", "c\{cluster}"),
      ("tier", if i % 2 == 0 { "pro" } else { "free" }),
    ])
  }
  let t1 = @env.now()
  let n_queries = 25
  let mut recall_sum = 0.0
  let t2 = @env.now()
  for q = 0; q < n_queries; q = q + 1 {
    let qv = synthetic_vec(90000 + q, dim, q % 8)
    let approx = idx.search(qv, 10)
    let truth = @hnsw.exact_knn_search(@hnsw.Metric::Cosine, corpus, qv, 10)
    recall_sum += @hnsw.recall_at_k(approx, truth)
  }
  let t3 = @env.now()
  let snap = idx.to_bytes()
  let reloaded = @hnsw.HnswIndex::from_bytes(snap)
  let st = reloaded.stats()
  let avg_recall = recall_sum / n_queries.to_double()
  println(
    "HNSW DEMO n=\{n_vecs} dim=\{dim} | build=\{t1 - t0}ms | \{n_queries}x search+recall=\{t3 - t2}ms | Recall@10=\{avg_recall} | snapshot=\{snap.length()}B | max_layer=\{st.max_layer} | avg_deg0=\{st.avg_degree_layer0}",
  )
}

///|
fn read_i32_le(buf : Bytes, pos : Int32) -> Int32 {
  buf[pos].to_int() |
  (buf[pos + 1].to_int() << 8) |
  (buf[pos + 2].to_int() << 16) |
  (buf[pos + 3].to_int() << 24)
}

///|
fn read_f64_le(buf : Bytes, pos : Int32) -> Double {
  let mut acc = 0L
  for i = 0; i < 8; i = i + 1 {
    acc = acc | (buf[pos + i].to_int64() << (i * 8))
  }
  acc.reinterpret_as_double()
}

///|
/// Differential eval mode: reads raw binary matrix (`int32 n, int32 dim, n*dim float64 LE`)
/// for corpus & queries, indexes with HNSW, round-trips MHNSW1 snapshot, writes top-k IDs+distances CSV.
fn run_eval_bin(
  corpus_path : String,
  queries_path : String,
  snap_path : String,
  out_csv_path : String,
  metric_str : String,
) -> Unit raise @hnsw.HnswError {
  let c_bytes = @fs.read_file_to_bytes(corpus_path) catch {
    e => {
      println("FS err: \{@debug.to_string(e)}")
      return
    }
  }
  let q_bytes = @fs.read_file_to_bytes(queries_path) catch {
    e => {
      println("FS err: \{@debug.to_string(e)}")
      return
    }
  }
  let n = read_i32_le(c_bytes, 0)
  let dim = read_i32_le(c_bytes, 4)
  let nq = read_i32_le(q_bytes, 0)
  let qdim = read_i32_le(q_bytes, 4)
  if dim != qdim {
    raise @hnsw.HnswError::DimensionMismatch(
      "Corpus dim \{dim} != query dim \{qdim}",
    )
  }
  let metric = match metric_str {
    "l2" => @hnsw.Metric::L2
    "dot" => @hnsw.Metric::DotProduct
    _ => @hnsw.Metric::Cosine
  }
  let cfg = @hnsw.HnswConfig::new(
    dim,
    metric~,
    m=16,
    ef_construction=150,
    ef_search=96,
  )
  let idx = @hnsw.HnswIndex::new(cfg)
  let mut pos = 8
  for i = 0; i < n; i = i + 1 {
    let v : Array[Double] = Array(capacity=dim)
    for _d = 0; _d < dim; _d = _d + 1 {
      v.push(read_f64_le(c_bytes, pos))
      pos += 8
    }
    idx.insert(i, v)
  }
  // Persist MHNSW1 snapshot to disk & reload from disk to verify persistence end-to-end!
  let snap = idx.to_bytes()
  @fs.write_bytes_to_file(snap_path, snap) catch {
    e => {
      println("FS write err: \{@debug.to_string(e)}")
      return
    }
  }
  let snap_read = @fs.read_file_to_bytes(snap_path) catch {
    e => {
      println("FS read err: \{@debug.to_string(e)}")
      return
    }
  }
  let reloaded = @hnsw.HnswIndex::from_bytes(snap_read)

  let sb = StringBuilder()
  sb.write_string("query_idx,rank,id,distance\n")
  let mut qpos = 8
  for q = 0; q < nq; q = q + 1 {
    let qv : Array[Double] = Array(capacity=dim)
    for _d = 0; _d < dim; _d = _d + 1 {
      qv.push(read_f64_le(q_bytes, qpos))
      qpos += 8
    }
    let hits = reloaded.search(qv, 10)
    for r = 0; r < hits.length(); r = r + 1 {
      sb.write_string("\{q},\{r},\{hits[r].id()},\{hits[r].distance()}\n")
    }
  }
  @fs.write_string_to_file(out_csv_path, sb.to_string(), encoding="utf8") catch {
    e => {
      println("FS csv write err: \{@debug.to_string(e)}")
      return
    }
  }
  println(
    "OK eval-bin [\{metric_str}]: n=\{n} dim=\{dim} nq=\{nq} snapshot=\{snap.length()}B",
  )
}

///|
fn main {
  let args = @env.args()
  let cmd = if args.length() >= 2 { args[1] } else { "demo" }
  try {
    match cmd {
      "demo" => run_demo_and_bench(600, 32)
      "bench" => {
        let n = if args.length() >= 3 {
          @string.parse_int(args[2]) catch {
            _ => 1000
          }
        } else {
          1000
        }
        let dim = if args.length() >= 4 {
          @string.parse_int(args[3]) catch {
            _ => 64
          }
        } else {
          64
        }
        run_demo_and_bench(n, dim)
      }
      "eval-bin" => {
        if args.length() < 7 {
          println(
            "Usage: moon_hnsw eval-bin <corpus.bin> <queries.bin> <snap.hnsw> <out.csv> <cosine|l2|dot>",
          )
          return
        }
        run_eval_bin(args[2], args[3], args[4], args[5], args[6])
      }
      _ =>
        println(
          "Unknown cmd: \{cmd}. Supported: demo | bench [N] [DIM] | eval-bin ...",
        )
    }
  } catch {
    e => println("HnswError: \{e}")
  }
}
