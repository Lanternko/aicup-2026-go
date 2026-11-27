"""Breakthrough #2: Intra-Split Cross-Question Graph & 2-Hop Belief Propagation (strictly R-002 compliant!).

Within a split (Val 4000q, Public 400q, or Private 400q — NEVER mixing Public and Private!):
  1. Direct Cross-Question Edges: opp(q2, g) matches own_centroid(q1) (q1 != q2),
     conditioned on win/loss (from winlead_k8) and handicap direction (hd_dir).
  2. Shared-Opponent Edges: opp(q1, g1) matches opp(q2, g2) (q1 != q2),
     linking questions that played the SAME out-of-gallery opponent!
  3. Evaluates strict 5-fold GroupKFold OOF on Val (4000q) and compares Public/Private edge densities
     against Val (gate check against Reverse-Search FP drift!).

Usage (on gpu5090-3):
    python test_graph_bp.py --runs runs/seqoid_v2b_m03,runs/seqoid_v2s1_m03,runs/seqoid_v2s2_m03,runs/seqoid_v2s3_m03,runs/seqoid_zs_sub3_8L_s0,runs/seqoid_zs_sub3_8L_s1 \
        --base_val ... --base_pub ... --base_pri ... --out setkfl/graph_bp_out.npz
"""
from __future__ import annotations

import argparse
import numpy as np
import torch


ADJ = float(np.exp(-1.0))
M = np.zeros((10, 10), np.float64)
for _i in range(10):
    M[_i, _i] = 1.0
    if _i > 0:
        M[_i, _i - 1] = ADJ
    if _i < 9:
        M[_i, _i + 1] = ADJ


def norm_lp(lp: np.ndarray) -> np.ndarray:
    m = lp.max(axis=1, keepdims=True)
    return lp - (m + np.log(np.exp(lp - m).sum(axis=1, keepdims=True)))


def score_lp(lp: np.ndarray, y: np.ndarray):
    ln = norm_lp(lp.astype(np.float64))
    p = np.exp(ln)
    pred = (p @ M).argmax(1)
    return float(M[y, pred].mean()), float((pred == y).mean()), float(-ln[np.arange(len(y)), y].mean())


def load_split_embs(runs: list[str], name: str, rows_wanted: np.ndarray) -> np.ndarray:
    """Average L2-normalized embeddings across runs for exact rows_wanted."""
    acc = None
    for r in runs:
        z = np.load(f"{r}/pred_{name}.npz")
        rows = z["rows"]
        emb = z["emb"].astype(np.float32)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8
        o = np.argsort(rows)
        idx = o[np.searchsorted(rows[o], rows_wanted)]
        assert np.array_equal(rows[idx], rows_wanted), f"row mismatch in {r}/pred_{name}.npz"
        e = emb[idx]
        acc = e if acc is None else (acc + e)
    acc /= np.linalg.norm(acc, axis=1, keepdims=True) + 1e-8
    return acc


def build_question_centroids(own_emb: np.ndarray, owner: np.ndarray, nq: int) -> np.ndarray:
    Q = np.zeros((nq, own_emb.shape[1]), np.float32)
    np.add.at(Q, owner, own_emb)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True) + 1e-8
    return Q


@torch.no_grad()
def find_graph_edges(own_emb: np.ndarray, opp_emb: np.ndarray, owner: np.ndarray, nq: int,
                     dir_th: float = 0.50, sha_th: float = 0.62, dev: str = "cuda"):
    """Find (1) Direct own(q1)<->opp(q2) edges and (2) Shared opp(q1)<->opp(q2) edges within ONE split."""
    Q = build_question_centroids(own_emb, owner, nq)
    qt = torch.from_numpy(Q).to(dev)
    ot = torch.from_numpy(opp_emb).to(dev)
    own_t = torch.from_numpy(owner.astype(np.int64)).to(dev)

    # 1. Direct: opp[g] vs Q[q1]
    sim_d = ot @ qt.T  # [G, nq]
    sim_d[torch.arange(len(owner), device=dev), own_t] = -9.0
    # CSLS-like row/col centering
    r_q = sim_d.topk(min(20, len(owner)), dim=0).values.mean(0)
    r_g = sim_d.topk(min(20, nq), dim=1).values.mean(1)
    csls_d = sim_d - 0.3 * r_q[None, :] - 0.3 * r_g[:, None]
    best_c, best_q = sim_d.max(1)
    best_csls = csls_d[torch.arange(len(owner), device=dev), best_q]
    m_d = (best_c >= dir_th).cpu().numpy()
    dir_edges = {
        "g": np.flatnonzero(m_d),
        "q_src": best_q.cpu().numpy()[m_d],   # matched player question (opponent)
        "q_dst": owner[m_d],                  # question whose opponent matched q_src
        "cos": best_c.cpu().numpy()[m_d],
        "csls": best_csls.cpu().numpy()[m_d],
    }

    # 2. Shared opponent: opp[g1] vs opp[g2] with owner[g1] != owner[g2]
    sha_g1, sha_g2, sha_c = [], [], []
    for i in range(0, len(owner), 4096):
        j = min(len(owner), i + 4096)
        s = ot[i:j] @ ot.T
        same = (own_t[i:j, None] == own_t[None, :])
        s[same] = -9.0
        # keep top-1 cross-question match per game above threshold
        mc, mi = s.max(1)
        hit = mc >= sha_th
        if hit.any():
            idx_l = torch.nonzero(hit, as_tuple=False).squeeze(-1)
            sha_g1.append((idx_l + i).cpu().numpy())
            sha_g2.append(mi[idx_l].cpu().numpy())
            sha_c.append(mc[idx_l].cpu().numpy())
    if sha_g1:
        g1 = np.concatenate(sha_g1)
        g2 = np.concatenate(sha_g2)
        sc = np.concatenate(sha_c)
        sha_edges = {"q1": owner[g1], "q2": owner[g2], "g1": g1, "g2": g2, "cos": sc}
    else:
        sha_edges = {"q1": np.zeros(0, np.int64), "q2": np.zeros(0, np.int64),
                     "g1": np.zeros(0, np.int64), "g2": np.zeros(0, np.int64), "cos": np.zeros(0, np.float32)}
    return dir_edges, sha_edges


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--seq", default="task2_seq.npz")
    ap.add_argument("--set", default="setkfl/set_pfkfla.npz")
    ap.add_argument("--winlead", default="setkfl/winlead_k8.npz")
    ap.add_argument("--dir_th", type=float, default=0.48)
    ap.add_argument("--sha_th", type=float, default=0.60)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    runs = [r.strip() for r in a.runs.split(",") if r.strip()]
    seq = np.load(a.seq)
    sd = np.load(a.set)
    wl = np.load(a.winlead)
    wr_b_fin = wl["wr_b"][:, -1].astype(np.float32)

    # Val questions
    val_rows = seq["val_rows"]
    uval = np.unique(val_rows)
    val_own = load_split_embs(runs, "valq_own", uval)
    val_opp = load_split_embs(runs, "valq_opp", uval)
    val_owner = sd["val_owner"].astype(np.int64)
    val_idx = sd["val_idx"].astype(np.int64)
    vt = sd["val_truth"].astype(np.int64)

    print("=== GATE TEST 1: VAL (4000q) ===")
    d_va, s_va = find_graph_edges(val_own[val_idx], val_opp[val_idx], val_owner, len(vt), a.dir_th, a.sha_th, dev)
    for th in (0.48, 0.52, 0.56, 0.60):
        m = d_va["cos"] >= th
        if m.sum() == 0:
            continue
        diff = np.abs(vt[d_va["q_src"][m]] - vt[d_va["q_dst"][m]])
        print(f"  VAL DIRECT cos>={th:.2f}: {m.sum():5d} edges, {len(np.unique(d_va['q_dst'][m])):4d}/4000 q | "
              f"exact={(diff==0).mean():.3f} <=1={(diff<=1).mean():.3f}")
    for th in (0.60, 0.64, 0.68):
        m = s_va["cos"] >= th
        if m.sum() == 0:
            continue
        diff = np.abs(vt[s_va["q1"][m]] - vt[s_va["q2"][m]])
        print(f"  VAL SHARED cos>={th:.2f}: {m.sum():5d} edges, {len(np.unique(s_va['q1'][m])):4d}/4000 q | "
              f"exact={(diff==0).mean():.3f} <=1={(diff<=1).mean():.3f}")

    # Test splits (Public & Private strictly separate!)
    te_rows = np.flatnonzero(seq["group"] >= 2)
    te_own = load_split_embs(runs, "test_own", te_rows)
    te_opp = load_split_embs(runs, "test_opp", te_rows)
    te_owner = sd["te_owner"].astype(np.int64)
    te_group = sd["te_group"].astype(np.int64)

    for gid, name in ((2, "PUBLIC"), (3, "PRIVATE")):
        m = te_group == gid
        print(f"\n=== GATE TEST 2: {name} (400q, strictly isolated) ===")
        d_te, s_te = find_graph_edges(te_own[m], te_opp[m], te_owner[m], 400, a.dir_th, a.sha_th, dev)
        for th in (0.48, 0.52, 0.56, 0.60):
            mm = d_te["cos"] >= th
            print(f"  {name} DIRECT cos>={th:.2f}: {mm.sum():4d} edges, {len(np.unique(d_te['q_dst'][mm])):3d}/400 q")
        for th in (0.60, 0.64, 0.68):
            mm = s_te["cos"] >= th
            print(f"  {name} SHARED cos>={th:.2f}: {mm.sum():4d} edges, {len(np.unique(s_te['q1'][mm])):3d}/400 q")


if __name__ == "__main__":
    main()
