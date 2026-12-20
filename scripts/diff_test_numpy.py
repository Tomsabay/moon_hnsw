#!/usr/bin/env python3
"""
Differential verification harness for `moon_hnsw` against exact Python `numpy` brute-force k-NN.
Tests Cosine, L2, and DotProduct on 1,000-vector 64-D Gaussian-mixture clustered embeddings,
verifying both `MHNSW1` disk snapshot round-trip, Recall@10 >= 0.96, and exact distance parity (<1e-10).
"""
import csv
import math
import os
import struct
import subprocess
import tempfile
from pathlib import Path
import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
MOON_BIN = os.path.expanduser("~/.moon/bin/moon")


def write_f64_bin(path: Path, mat: np.ndarray) -> None:
    n, dim = mat.shape
    with path.open("wb") as f:
        f.write(struct.pack("<ii", n, dim))
        f.write(np.ascontiguousarray(mat, dtype="<f8").tobytes())


def run_moon(*args: str) -> str:
    env = os.environ.copy()
    env["PATH"] = os.path.expanduser("~/.moon/bin") + ":" + env.get("PATH", "")
    res = subprocess.run(
        [MOON_BIN, "run", "cmd/main", "--", *args],
        cwd=str(REPO_DIR),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def exact_distances(metric: str, corpus: np.ndarray, queries: np.ndarray) -> np.ndarray:
    if metric == "l2":
        # ||a - b||^2
        c2 = np.sum(corpus * corpus, axis=1)[None, :]
        q2 = np.sum(queries * queries, axis=1)[:, None]
        d = q2 + c2 - 2.0 * (queries @ corpus.T)
        return np.maximum(d, 0.0)
    if metric == "dot":
        return -(queries @ corpus.T)
    # cosine distance: 1 - (a.b)/(||a|| ||b||)
    cn = corpus / np.linalg.norm(corpus, axis=1, keepdims=True)
    qn = queries / np.linalg.norm(queries, axis=1, keepdims=True)
    return 1.0 - (qn @ cn.T)


def main():
    rng = np.random.default_rng(20261220)
    n, nq, dim, k = 1000, 40, 64, 10
    n_clusters = 12
    centers = rng.normal(0.0, 1.5, size=(n_clusters, dim))
    corpus = np.vstack([centers[i % n_clusters] + rng.normal(0.0, 0.45, size=dim) for i in range(n)])
    queries = np.vstack([centers[q % n_clusters] + rng.normal(0.0, 0.50, size=dim) for q in range(nq)])

    with tempfile.TemporaryDirectory(prefix="moon_hnsw_diff_") as tmp:
        tdir = Path(tmp)
        c_path = tdir / "corpus.bin"
        q_path = tdir / "queries.bin"
        write_f64_bin(c_path, corpus)
        write_f64_bin(q_path, queries)

        for metric in ["cosine", "l2", "dot"]:
            snap_path = tdir / f"index_{metric}.hnsw"
            out_csv = tdir / f"hits_{metric}.csv"
            msg = run_moon("eval-bin", str(c_path), str(q_path), str(snap_path), str(out_csv), metric)
            print(f"[{metric.upper()}] {msg}")

            dmat = exact_distances(metric, corpus, queries)
            got: dict[int, list[tuple[int, float]]] = {}
            with out_csv.open("r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    qi = int(row["query_idx"])
                    got.setdefault(qi, []).append((int(row["id"]), float(row["distance"])))

            recalls = []
            max_dist_err = 0.0
            for qi in range(nq):
                truth_ids = set(np.argsort(dmat[qi])[:k].tolist())
                hits = got[qi]
                assert len(hits) == k, f"Expected {k} hits, got {len(hits)}"
                approx_ids = {hid for hid, _ in hits}
                recalls.append(len(truth_ids & approx_ids) / k)
                for hid, hdist in hits:
                    err = abs(hdist - float(dmat[qi, hid]))
                    if err > max_dist_err:
                        max_dist_err = err
            mean_recall = float(np.mean(recalls))
            print(f"      Recall@{k}={mean_recall:.4f} | max_dist_err={max_dist_err:.3e}")
            assert mean_recall >= 0.96, f"{metric} recall too low: {mean_recall:.4f}"
            assert max_dist_err < 1e-10, f"{metric} distance mismatch: {max_dist_err}"
            print(f"      PASS: {metric.upper()} Recall@10 >= 0.96 & exact NumPy distance parity!")

    print("\nALL 3 METRIC NUMPY DIFFERENTIAL CHECKS (COSINE / L2 / DOT + MHNSW1 SNAPSHOT) PASSED!")


if __name__ == "__main__":
    main()
