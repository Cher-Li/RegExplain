"""E3 helpers reused by Part C; copied from main bbeb186 without editing A/B."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import dice_ml
from dice_ml.utils.helpers import DataTransfomer
L, K = 101, 4
WIN = np.arange(30, 71)
cols = [f"p{i:03d}" for i in range(L)]
ACGT = "ACGT"
LUT = np.zeros(128, dtype=np.int64)
for i, c in enumerate(ACGT): LUT[ord(c)] = i


def to_ints(strs): return LUT[np.frombuffer("".join(strs).encode(), dtype=np.uint8)].reshape(len(strs), -1)

def to_str(a): return "".join(ACGT[i] for i in a)

def hamming(a, b): return sum(x != y for x, y in zip(a, b))

def gc(s): return (s.count("G") + s.count("C")) / len(s)

def load_cnn(path): # same architecture as E1; outputs logits
    cnn = nn.Sequential(nn.Conv1d(4, 64, 15, padding=7), nn.ReLU(), nn.MaxPool1d(2),
                        nn.Conv1d(64, 64, 7, padding=3), nn.ReLU(), nn.MaxPool1d(50),
                        nn.Flatten(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
    cnn.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state_dict"])
    cnn.eval()
    for q in cnn.parameters(): q.requires_grad_(False)
    return cnn

def prob(cnn, ints): # (n, 101) int array -> P(bound), shape (n,)
    ints = np.asarray(ints, dtype=np.int64)
    with torch.no_grad():
        return np.concatenate([
            torch.sigmoid(cnn(torch.from_numpy(np.eye(4, dtype=np.float32)[ints[i:i + 1024]].transpose(0, 2, 1)))).numpy().ravel()
            for i in range(0, len(ints), 1024)])

class FlatWrapper(nn.Module): # PDF Section 6
    def __init__(self, cnn, enc):
        super().__init__(); self.cnn = cnn
        idx = {}
        for j, c in enumerate(enc):
            pos, base = c.rsplit("_", 1)
            idx[(int(pos[1:]), ACGT.index(base))] = j
        perm = np.array([[idx[(p, b)] for p in range(L)] for b in range(4)])
        self.register_buffer("perm", torch.tensor(perm.ravel()))
    def forward(self, x):
        x = x.float(); squeeze = (x.dim() == 1)
        if squeeze: x = x.unsqueeze(0)
        z = x[:, self.perm].reshape(-1, 4, L)
        o = torch.sigmoid(self.cnn(z)).reshape(-1, 1)
        return o[0] if squeeze else o

class SeqModel: # sklearn-style object for the genetic method
    def __init__(self, cnn): self.cnn = cnn
    def predict_proba(self, X):
        a = np.ascontiguousarray(X[cols].to_numpy().astype("U1"))
        p = prob(self.cnn, LUT[a.view(np.uint32).reshape(a.shape)])
        return np.column_stack([1 - p, p])
    def predict(self, X): return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

def frame(ints, labels=None):
    df = pd.DataFrame([list(to_str(r)) for r in ints], columns=cols)
    if labels is not None: df["bound"] = np.asarray(labels).astype(int)
    return df

def build_dice(cnn, Xs, ys):
    df = frame(Xs, ys)
    d = dice_ml.Data(dataframe=df, continuous_features=[], outcome_name="bound")
    t = DataTransfomer("ohe-min-max"); t.feed_data_params(d); t.initialize_transform_func()
    enc = [c for c in t.transform(df.iloc[[0]]).columns if c != "bound"]
    wrapper = FlatWrapper(cnn, enc).eval()
    m_pyt = dice_ml.Model(model=wrapper, backend="PYT", func="ohe-min-max")
    m_sk = dice_ml.Model(model=SeqModel(cnn), backend="sklearn")
    return dict(df=df, t=t, enc=enc, wrapper=wrapper,
                grad=dice_ml.Dice(d, m_pyt, method="gradient"),
                gen=dice_ml.Dice(d, m_sk, method="genetic"))

def extract(cfs): # DiCE result -> list of sequence strings
    df = cfs.cf_examples_list[0].final_cfs_df
    return [] if df is None or len(df) == 0 else ["".join(r) for r in df[cols].astype(str).to_numpy()]




def diversity(g): # mean pairwise Hamming among valid CFs of one query
    s = list(g.seq); pairs = [(i, j) for i in range(len(s)) for j in range(i + 1, len(s))]
    return np.mean([hamming(s[i], s[j]) for i, j in pairs]) if pairs else np.nan
