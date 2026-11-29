"""Part C: E4 and Ledidi, using the saved E1/E3 inputs. Run from repo root."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import argparse
import contextlib
import hashlib
import io
import json
import random
import time
import warnings
from types import MethodType
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from captum.attr import DeepLiftShap
from .e3_helpers import (WIN, cols, K, to_ints, to_str, prob, load_cnn,
                         build_dice, extract)
from build_tier1 import dinuc_shuffle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "e4_results"
SEED = 565
METHODS = ["gradient", "genetic", "greedy"]
ATTRS = ["ISM", "DeepLIFT"]
STATE = {}


class InitializationExhausted(RuntimeError):
    pass


def bounded_random_init(self, num_inits, features_to_vary, query_instance, desired_class, desired_range):
    """Bound DiCE 0.12's otherwise infinite positive-only initialization loop.

    With five editable bases enumerate the whole 4**5 space. Otherwise draw
    8192 candidates. This only replaces the random initialization fallback;
    the KD initialization, genetic objective and evolution are unchanged.
    """
    ids = [self.data_interface.feature_names.index(c) for c in features_to_vary]
    if len(ids) <= 5:
        grid = np.indices((4,) * len(ids)).reshape(len(ids), -1).T
    else:
        grid = np.random.randint(0, 4, (8192, len(ids)))
    candidates = np.repeat(np.asarray(query_instance).reshape(1, -1), len(grid), axis=0)
    for j, col in enumerate(ids):
        candidates[:, col] = np.asarray(self.feature_range[self.data_interface.feature_names[col]])[grid[:, j]]
    predictions = self.predict_fn_scores(candidates)
    valid = np.array([self.is_cf_valid(p) for p in predictions])
    candidates = candidates[valid]
    if not len(candidates):
        raise InitializationExhausted("No valid random initialization within the declared candidate budget")
    return candidates[np.arange(num_inits) % len(candidates)]


def save_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def setup():
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore", category=UserWarning)
    OUT.mkdir(exist_ok=True)
    d = np.load(ROOT / "e1_results/tier0_seed565/data.npz")
    q = pd.read_csv(ROOT / "e3_results/queries_tier0.csv")
    x = to_ints(q.seq.tolist())
    assert np.array_equal(x, d["X_test"][q.test_index])
    cnn = load_cnn(ROOT / "e1_results/tier0_seed565/model.pt")
    cnn2 = load_cnn(ROOT / "e1_results/tier0_seed566/model.pt")
    error = float(np.max(np.abs(prob(cnn, x) - q.p_model1)))
    assert error < 1e-5, f"Model predictions do not match E3: {error}"
    assert (prob(cnn, x) < .5).all()
    return d, q, x, cnn, cnn2


def attribute():
    d, q, x, cnn, _ = setup()
    effects, dl = [], []
    refs_saved, residual = [], []
    # Clone boundaries match E2's Captum workaround for adjacent max-pool hooks.
    class CopyTensor(nn.Module):
        def forward(self, z):
            return z.clone()
    layers = []
    for layer in cnn:
        if isinstance(layer, nn.MaxPool1d):
            layers.append(CopyTensor())
        layers.append(layer)
    model = nn.Sequential(*layers, nn.Sigmoid()).eval()
    for qi, seq in zip(q.test_index, x):
        pos = np.repeat(np.arange(101), 3)
        mutants = np.repeat(seq[None], 303, axis=0)
        mutants[np.arange(303), pos] = (seq[pos] + np.tile([1, 2, 3], 101)) % 4
        effects.append((prob(cnn, seq[None])[0] - prob(cnn, mutants)).reshape(101, 3))
        rng = random.Random(SEED + int(qi))
        refs = to_ints([dinuc_shuffle(to_str(seq), rng) for _ in range(10)])
        refs = torch.from_numpy(np.eye(4, dtype=np.float32)[refs].transpose(0, 2, 1))
        z = torch.from_numpy(np.eye(4, dtype=np.float32)[seq[None]].transpose(0, 2, 1))
        a = DeepLiftShap(model).attribute(z.requires_grad_(), baselines=refs)
        v = a.detach().numpy()[0].sum(0)
        dl.append(v)
        refs_saved.append(refs.numpy())
        with torch.no_grad():
            expected = model(z).item() - model(refs).mean().item()
        residual.append(float(v.sum() - expected))
    effects = np.array(effects)
    np.savez_compressed(OUT / "query_attributions.npz", query_ids=q.test_index.to_numpy(),
                        sequences=x, mutation_effects=effects, ISM=effects.mean(2),
                        DeepLIFT=np.array(dl), shuffled_references=np.array(refs_saved),
                        completeness_residual=np.array(residual))
    print("Attributions saved for", len(q), "E3 queries; max completeness residual", max(map(abs, residual)), flush=True)


def ranking(values, query):
    # Seeded tie-breaking only; rank original-input |attribution| within the editable window.
    rng = np.random.default_rng(SEED + int(query))
    return WIN[np.lexsort((rng.random(len(WIN)), -np.abs(values[WIN])))]


def overlap():
    _, q, _, cnn, _ = setup()
    a = np.load(OUT / "query_attributions.npz")
    cf = pd.read_csv(ROOT / "e3_results/counterfactuals_tier0.csv")
    cf = cf[cf.valid].copy()
    assert np.max(np.abs(prob(cnn, to_ints(cf.seq.tolist())) - cf.p1)) < 1e-5
    rows = []
    for i, query in enumerate(q.test_index):
        for attr in ATTRS:
            order = ranking(a[attr][i], query)
            for k in [5, 10]:
                top = set(order[:k].tolist())
                for r in cf[cf["query"] == query].itertuples():
                    edits = {j for j, (b, c) in enumerate(zip(r.orig, r.seq)) if b != c}
                    assert edits.issubset(set(WIN))
                    hit = len(edits & top)
                    # Exact expected precision for random d-position edits in the same window.
                    rows.append(dict(query=int(query), method=r.method, cf=int(r.cf),
                                     attribution=attr, k=k, edits=len(edits), overlap=hit,
                                     precision=hit/k, random_precision=len(edits)/len(WIN),
                                     edit_precision=hit/len(edits), random_edit_precision=k/len(WIN)))
    pd.DataFrame(rows).to_csv(OUT / "overlap_per_cf.csv", index=False)


def greedy(cnn, seq, positions, k=4):
    """E3's four first-step starts, with the allowed positions made explicit."""
    positions = np.array(positions, dtype=int)
    if not len(positions):
        return []
    pos = np.repeat(positions, 3)
    def moves(s):
        alt = (s[pos] + np.tile([1, 2, 3], len(positions))) % 4
        m = np.repeat(s[None], len(pos), axis=0)
        m[np.arange(len(pos)), pos] = alt
        return m, prob(cnn, m)
    m, p = moves(seq)
    order = np.argsort(-p)
    result = []
    for start in order[:k]:
        s, pc, steps = m[start].copy(), p[start], 1
        while pc < .5 and steps < len(positions):
            candidates, scores = moves(s)
            best = int(np.argmax(scores))
            s, pc, steps = candidates[best], scores[best], steps + 1
        result.append(to_str(s))
    return result


def worker_init():
    d, q, x, cnn, cnn2 = setup()
    STATE.update(d=d, q=q, x=x, cnn=cnn, cnn2=cnn2, dice=None)
    cached = OUT / "search_results.json"
    STATE["search_cache"] = {}
    if cached.exists():
        for r in json.loads(cached.read_text()):
            key = f"{r['method']}_{r['query']}_{r['attribution']}_{r['k']}_{r['mode']}_{r['control']}"
            STATE["search_cache"][key] = r
    cached = OUT / "ledidi_runs.json"
    STATE["ledidi_cache"] = {}
    if cached.exists():
        STATE["ledidi_cache"] = {(r["query"], r["restart"]): r for r in json.loads(cached.read_text())}


def search(task):
    """A separate deterministic search for each method/query/constraint."""
    method, i, attr, k, mode, control = task
    qid = int(STATE["q"].test_index.iloc[i])
    key = f"{method}_{qid}_{attr}_{k}_{mode}_{control}"
    if key in STATE["search_cache"]:
        return STATE["search_cache"][key]
    folder = OUT / "searches"
    folder.mkdir(exist_ok=True)
    dest = folder / f"{key}.json"
    if dest.exists():
        return json.loads(dest.read_text())
    a = np.load(OUT / "query_attributions.npz")
    top = ranking(a[attr][i], qid)[:k] if attr in ATTRS else np.array([], dtype=int)
    if control == "random":
        # Same random set for both attribution methods; no dependence on generated CFs.
        top = np.random.default_rng(200000 + qid + k).choice(WIN, k, replace=False)
    positions = top if mode == "only_top" else np.setdiff1d(WIN, top)
    if mode == "unrestricted":
        positions = WIN
    seed = 100000 + qid * 100 + METHODS.index(method)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    seq, cnn = STATE["x"][i], STATE["cnn"]
    start = time.perf_counter()
    status = "completed"
    if method == "greedy":
        strings = greedy(cnn, seq, positions, k=1)
    else:
        if STATE["dice"] is None:
            d = STATE["d"]
            STATE["dice"] = build_dice(cnn, d["X_train"][:2000], d["y_train"][:2000])
            STATE["dice"]["gen"].do_random_init = MethodType(bounded_random_init, STATE["dice"]["gen"])
        exp = STATE["dice"]["grad" if method == "gradient" else "gen"]
        # E4 measures whether a query can flip, not E3's diverse-set yield.
        args = dict(total_CFs=1, desired_class=1, features_to_vary=[cols[p] for p in positions])
        if method == "gradient":
            args.update(min_iter=100, max_iter=500)
        if method == "genetic":
            args["proximity_weight"] = 0.0
            args["maxiterations"] = 100
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try:
                strings = extract(exp.generate_counterfactuals(pd.DataFrame([list(to_str(seq))], columns=cols), **args))
            except InitializationExhausted:
                status = "initialization_budget_exhausted"
                strings = []
            except Exception as e:
                # DiCE uses this exception for an unsuccessful search. Other errors are bugs.
                if "No counterfactuals found" not in str(e):
                    raise
                strings = []
    elapsed = time.perf_counter() - start
    valid = []
    predictions = prob(cnn, to_ints(strings)).tolist() if strings else []
    for s, p in zip(strings, predictions):
        edits = {j for j, (b, c) in enumerate(zip(to_str(seq), s)) if b != c}
        assert edits.issubset(set(positions)), f"Frozen position changed: {key}"
        if p >= .5 and s not in valid and s != to_str(seq):
            valid.append(s)
    result = dict(method=method, query=qid, attribution=attr, k=k, mode=mode, control=control,
                  seed=seed, allowed=sorted(map(int, positions)), sequences=strings,
                  probabilities=predictions, valid_sequences=valid, n_valid=len(valid),
                  success=bool(valid), seconds=elapsed, status=status)
    save_json(dest, result)
    return result


def constraints(workers=4, limit=None, controls=False):
    _, q, _, _, _ = setup()
    tasks = []
    for i in range(min(limit or len(q), len(q))):
        for method in METHODS:
            # Fresh, seeded unconstrained control with the same search budget.
            tasks.append((method, i, "none", 0, "unrestricted", "attribution"))
            for attr in ATTRS:
                for k in [5, 10]:
                    for mode in ["only_top", "freeze_top"]:
                        tasks.append((method, i, attr, k, mode, "attribution"))
            if controls:
                for k in [5, 10]:
                    for mode in ["only_top", "freeze_top"]:
                        tasks.append((method, i, "ISM", k, mode, "random"))
    with ProcessPoolExecutor(max_workers=workers, initializer=worker_init) as pool:
        futures = {pool.submit(search, t): t for t in tasks}
        for j, future in enumerate(as_completed(futures), 1):
            r = future.result()
            if j % 10 == 0 or j == len(tasks):
                print(f"E4 searches {j}/{len(tasks)}; last {r['method']}, query {r['query']}, {r['mode']}, success={r['success']}", flush=True)


def ledidi_task(task):
    from ledidi import ledidi
    i, restart = task
    qid = int(STATE["q"].test_index.iloc[i])
    if (qid, restart) in STATE["ledidi_cache"]:
        return STATE["ledidi_cache"][(qid, restart)]
    folder = OUT / "ledidi_runs"
    folder.mkdir(exist_ok=True)
    path = folder / f"{qid}_{restart}.json"
    if path.exists():
        return json.loads(path.read_text())
    seq, cnn = STATE["x"][i], STATE["cnn"]
    x = torch.from_numpy(np.eye(4, dtype=np.float32)[seq[None]].transpose(0, 2, 1))
    frozen = torch.ones(101, dtype=torch.bool)
    frozen[WIN] = False
    start = time.perf_counter()
    # Predeclared parameters, no test-motif or transfer-model feedback in the search.
    # Each independent restart returns one candidate; no rejection sampling for validity.
    result = ledidi(nn.Sequential(cnn, nn.Sigmoid()), x, torch.tensor([[1.0]]),
                    device="cpu", n_repeats=1, batch_size=8, max_iter=1000,
                    early_stopping_iter=100, l=.01, lr=1., input_mask=frozen,
                    output_loss=nn.BCELoss(), random_state=300000+qid*4+restart,
                    verbose=False)
    candidate = result[0].detach().argmax(0).numpy()
    assert np.array_equal(candidate[np.setdiff1d(np.arange(101), WIN)], seq[np.setdiff1d(np.arange(101), WIN)])
    row = dict(query=qid, restart=restart, seq=to_str(candidate), orig=to_str(seq),
               p1=float(prob(cnn, candidate[None])[0]),
               p2=float(prob(STATE["cnn2"], candidate[None])[0]),
               seconds=time.perf_counter()-start, seed=300000+qid*4+restart)
    save_json(path, row)
    return row


def extension(workers=4, limit=None):
    _, q, _, _, _ = setup()
    tasks = [(i, j) for i in range(min(limit or len(q), len(q))) for j in range(K)]
    with ProcessPoolExecutor(max_workers=workers, initializer=worker_init) as pool:
        for j, r in enumerate(pool.map(ledidi_task, tasks), 1):
            if j % 8 == 0 or j == len(tasks):
                print(f"Ledidi {j}/{len(tasks)} restarts", flush=True)


def provenance():
    files = ["565RegExplain_E1.ipynb", "565RegExplain_E2.ipynb", "565RegExplain_E3.ipynb",
             "e1_results/tier0_seed565/model.pt", "e1_results/tier0_seed566/model.pt",
             "e1_results/tier0_seed565/data.npz", "e3_results/queries_tier0.csv",
             "e3_results/counterfactuals_tier0.csv"]
    versions = {p: version(p) for p in ["torch", "captum", "dice-ml", "ledidi", "tangermeme", "memelite", "numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "numba", "llvmlite"]}
    settings = dict(source_commit="bbeb1863cb6eca629ce84d0b76e850c54fa8d7d9", seed=SEED,
                    n_queries=30, e3_ledidi_counterfactuals_per_query=4, e4_counterfactuals_per_query=1,
                    window=[30, 70], rank="absolute original-input attribution within window",
                    ISM="mean original-minus-mutant over 3 substitutions; same as E2",
                    DeepLIFT="mean maps over 10 separate dinucleotide shuffles; same as E2",
                    reference_seed="565 + test_index", top_k=[5, 10],
                    overlap_denominator="k; exact random expectation d_H / 41",
                    necessity="query success with only top-k editable",
                    sufficiency="fraction of unrestricted-success queries losing all valid CFs after freezing top-k",
                    dice="E4 requests one CF per query/condition (query existence, not E3 diversity); gradient min_iter=100/max_iter=500; genetic maxiterations=100, proximity_weight=0; same budgets in fresh unrestricted controls; other E3 defaults; bounded genetic random initialization fallback (4**5 exhaustive when <=5 mutable, otherwise 8192 draws)",
                    ledidi=dict(version=versions["ledidi"], target=1., output_loss="BCELoss", l=.01,
                                batch_size=8, max_iter=1000, early_stopping_iter=100,
                                independent_restarts=4, returned="first candidate from each restart; no validity filtering"),
                    versions=versions,
                    sha256={f: hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files})
    save_json(OUT / "settings.json", settings)
    print("Provenance and versions saved.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["attribute", "overlap", "constraints", "ledidi", "provenance", "all"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="Smoke test only. Omit for all 30 queries.")
    parser.add_argument("--random-controls", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    setup()
    if args.stage in ["attribute", "all"]: attribute()
    if args.stage in ["overlap", "all"]: overlap()
    if args.stage in ["constraints", "all"]: constraints(args.workers, args.limit, args.random_controls)
    if args.stage in ["ledidi", "all"]: extension(args.workers, args.limit)
    if args.stage in ["provenance", "all"]: provenance()


if __name__ == "__main__":
    main()
