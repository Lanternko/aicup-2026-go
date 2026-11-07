"""Align the rank policies' per-game embeddings (``rankpolicy.py embed``) with ``set_pol.npz``.

    python setemb.py --out set_emb.npz [--dim 128]   # on the GPU box, next to set_pol.npz and task2_seq.npz

Training games take the embedding from the policy that did not train on them (pf0 for fold 1,
pf1 for fold 0); validation/test games get both (``*_f0`` / ``*_f1``), as the rank-policy features
in ``setdata``. A PCA fitted on a training sample reduces each 1024-d embedding to ``--dim``.
"""
from __future__ import annotations

import argparse

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="set_pol.npz")
    ap.add_argument("--seq", default="task2_seq.npz")
    ap.add_argument("--emb", default="runs/pf0/embed.npz,runs/pf1/embed.npz")
    ap.add_argument("--out", default="set_emb.npz")
    ap.add_argument("--dim", type=int, default=128)
    a = ap.parse_args()
    z = np.load(a.set)
    E = [np.load(p) for p in a.emb.split(",")]
    pos = [{r: i for i, r in enumerate(e["rows"])} for e in E]
    emb = [e["emb"] for e in E]

    def take(f, rows):
        return emb[f][[pos[f][r] for r in rows]].astype(np.float32)

    tr_rows = z["tr_rows"]
    in0 = np.array([r in pos[0] for r in tr_rows])
    assert np.all(in0 ^ np.array([r in pos[1] for r in tr_rows]))
    tr = np.zeros((len(tr_rows), emb[0].shape[1]), np.float32)
    tr[in0], tr[~in0] = take(0, tr_rows[in0]), take(1, tr_rows[~in0])

    rng = np.random.default_rng(0)
    S = tr[rng.choice(len(tr), 200_000, replace=False)]
    mu = S.mean(0)
    _, sv, Vt = np.linalg.svd(S - mu, full_matrices=False)
    W = Vt[:a.dim].T
    print(f"PCA {a.dim}: {np.sum(sv[:a.dim] ** 2) / np.sum(sv ** 2):.3f} of the variance", flush=True)
    proj = lambda X: ((X - mu) @ W).astype(np.float16)  # noqa: E731

    uval = np.unique(np.load(a.seq)["val_rows"])
    te = z["te_rows"]
    out = {"tr_E": proj(tr)}
    for f in (0, 1):
        out[f"val_E_f{f}"] = proj(take(f, uval))
        out[f"te_E_f{f}"] = proj(take(f, te))
    np.savez(a.out, **out)
    print(f"wrote {a.out}: " + ", ".join(f"{k} {v.shape}" for k, v in out.items()), flush=True)


if __name__ == "__main__":
    main()
