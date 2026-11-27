"""Score the validation-player augmentation test (setmodel --aug valaug.npz --aug_fold j).

    python -m task2.valaugeval data/runs/set/ens set_pfkfxa [--seeds 10]

Every question is predicted by the runs whose held-out player fold is the question's own fold
(``q_fold`` in data/set/valaug.npz), so each prediction is clean; the baseline is the same recipe without
--aug (set_<name>_s*). Paired difference over all 4000 questions, per fold, by N, player-bootstrap SE.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import evalkit as E
from .setens import norm
from .valsim import boot_se


def avg(paths):
    return norm(np.mean([np.load(p)["val_logp"] for p in paths], 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ens_dir")
    ap.add_argument("name")
    ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args()
    d = Path(a.ens_dir)
    g = np.load("data/set/valaug.npz")
    qf = g["q_fold"]
    s = np.load("data/seq/task2_seq.npz")
    truth, nq = s["val_truth"], s["val_sizes"]
    players = np.array([q["player_id"] for q in E.get_split(E.load_train())["questions"]])
    base = avg([d / f"{a.name}_s{k}" / "pred.npz" for k in range(a.seeds)])
    aug = np.zeros_like(base)
    for j in range(5):
        aug[qf == j] = avg([d / f"{a.name}_aug{j}_s{k}" / "pred.npz" for k in range(a.seeds)])[qf == j]
    sb = E.score(E.decide(np.exp(base)), truth)
    sa = E.score(E.decide(np.exp(aug)), truth)
    dd = sa - sb
    print(f"baseline {sb.mean():.4f}  +val players {sa.mean():.4f}  diff {dd.mean():+.4f} ± {boot_se(dd, players):.4f}")
    print("per fold:", " ".join(f"{dd[qf == j].mean():+.4f}" for j in range(5)))
    print("by N 5/10/15/20:", " ".join(f"{dd[nq == m].mean():+.4f}" for m in (5, 10, 15, 20)))
    nll = lambda L: -L[np.arange(len(truth)), truth].mean()
    print(f"question NLL {nll(base):.4f} -> {nll(aug):.4f}")


if __name__ == "__main__":
    main()
