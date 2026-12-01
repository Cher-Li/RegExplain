# identical to the simulating function in 565RegExplain_E1.ipynb just pulled out as a separate script
import argparse
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

BACKGROUND = np.array([0.3, 0.2, 0.2, 0.3]) # A, C, G, T
MOTIF = np.array([ # GATA1, rows = positions, cols = ACGT
    [.10, .05, .05, .80],
    [.03, .03, .91, .03],
    [.91, .03, .03, .03],
    [.03, .03, .03, .91],
    [.91, .03, .03, .03],
    [.88, .04, .04, .04],
    [.05, .05, .85, .05],
])
L, W = 101, 7


def information_content():
    assert np.allclose(MOTIF.sum(axis=1), 1)
    return float(np.sum(MOTIF * np.log2(MOTIF / BACKGROUND)))


def simulate(n, seed):
    """Return X (n, 101) int8 with A,C,G,T = 0..3, y (n,) float32, mask (n, 101) bool."""
    rng = np.random.default_rng(seed)
    X = rng.choice(4, size=(n, L), p=BACKGROUND).astype(np.int8)
    y = np.zeros(n, dtype=np.float32)
    mask = np.zeros((n, L), dtype=bool)
    for i in range(n // 2): # first half gets motifs, rows shuffled below
        starts = []
        n_copies = rng.integers(1, 4) # 1 to 3 copies
        while len(starts) < n_copies:
            s = rng.integers(0, 95)
            if all(abs(s - t) >= W for t in starts): # non-overlapping
                starts.append(s)
        for s in starts:
            for j in range(W):
                X[i, s + j] = rng.choice(4, p=MOTIF[j])
            mask[i, s:s + W] = True
        y[i] = 1
    order = rng.permutation(n)
    return X[order], y[order], mask[order]


def pwm_ceiling(X, y):
    """AUROC of the per-sequence maximum log-odds window score (Bayes-optimal scan)."""
    log_odds = np.log2(MOTIF / BACKGROUND)
    scores = np.zeros((len(X), L - W + 1))
    for j in range(W):
        scores += log_odds[j, X[:, j:j + L - W + 1]]
    return roc_auc_score(y, scores.max(axis=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--out", default="tier0_data")
    a = ap.parse_args()

    bits = information_content()
    print(f"Information content: {bits:.2f} bits")
    assert bits >= 8
    X, y, mask = simulate(a.n, a.seed)
    auc = pwm_ceiling(X, y)
    print(f"PWM-scan ceiling AUROC: {auc:.4f}")
    assert auc > 0.9, "Check the motif matrix, not the model."

    tr, va = slice(0, 7000), slice(7000, 8500)
    te = slice(8500, None)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    path = Path(a.out) / f"tier0_seed{a.seed}.npz"
    np.savez_compressed(path, X_train=X[tr], y_train=y[tr], X_val=X[va], y_val=y[va],
                        X_test=X[te], y_test=y[te], mask_test=mask[te],
                        motif=MOTIF, background=BACKGROUND)
    print("Wrote", path)
