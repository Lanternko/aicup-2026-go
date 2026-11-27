"""Average several set-model runs (``setmodel.py`` pred.npz) and write a Task 2 submission.

    python -m task2.setens data/runs/set/st_splitemb_s*/pred.npz --name t2_16_<改動>   # 命名規則見 data/submissions/README.md

Log-probs are averaged per question (geometric mean of the runs, renormalised); the decision is the
expected-score argmax. Prints the validation score of every run and of the average (the 4000
evalkit questions), writes ``data/task2_probs/<name>_{val,public,private}.npz`` and
``data/submissions/<name>.csv``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import evalkit as E
from .baseline import OUT_DIR, PROBS_DIR, validate

SEQ = Path("data/seq/task2_seq.npz")


def norm(L):
    L = L - L.max(1, keepdims=True)
    return L - np.log(np.exp(L).sum(1, keepdims=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("preds", nargs="+")
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    s = np.load(SEQ)
    truth, sizes = s["val_truth"], s["val_sizes"]
    runs = [np.load(p) for p in a.preds]
    for p, r in zip(a.preds, runs):
        print(f"{p}: val {E.score(E.decide(np.exp(r['val_logp'])), truth).mean():.4f}")
    out = {k: norm(np.mean([r[k] for r in runs], 0)) for k in ("val_logp", "public_logp", "private_logp")}
    rep = E.report(E.decide(np.exp(out["val_logp"])), truth, sizes)
    nll = -out["val_logp"][np.arange(len(truth)), truth].mean()
    print(f"average of {len(runs)}: " + " ".join(f"{k} {v:.4f}" for k, v in rep.items()) + f" nll {nll:.4f}")

    rows = []
    np.savez(PROBS_DIR / f"{a.name}_val.npz", logp=out["val_logp"])
    for sp in ("public", "private"):
        _, qids, _ = E.load_test(sp)
        L = out[f"{sp}_logp"]
        assert len(qids) == len(L)
        np.savez(PROBS_DIR / f"{a.name}_{sp}.npz", logp=L, qids=np.array(qids))
        rows += list(zip(qids, [E.RANKS[i] for i in E.decide(np.exp(L))]))
    sub = pd.DataFrame(rows, columns=["question_id", "pred_rank"])
    validate(sub)
    path = OUT_DIR / f"{a.name}.csv"
    sub.to_csv(path, index=False)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
