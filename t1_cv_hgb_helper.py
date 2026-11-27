import sys, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

d = np.load(sys.argv[1])
Xtr, ytr = d["Xtr"], d["ytr"]
logits = [np.zeros(d[f"Xv{i}"].shape[:2], np.float32) for i in range(4)]
for seed in range(3):
    clf = HistGradientBoostingClassifier(
        max_iter=500, learning_rate=0.05, max_leaf_nodes=31,
        min_samples_leaf=100, l2_regularization=1.0, random_state=seed
    ).fit(Xtr, ytr)
    for i in range(4):
        Xv = d[f"Xv{i}"]
        logits[i] += clf.decision_function(Xv.reshape(-1, Xv.shape[-1])).reshape(Xv.shape[:2]).astype(np.float32) / 3.0
np.savez(sys.argv[2], **{f"L{i}": logits[i] for i in range(4)})
