"""Protocol checks for Part C's saved results, including independent predictions."""
import json
import hashlib
import shutil
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from .run import ROOT, OUT, WIN, setup, ranking
from .e3_helpers import to_ints, prob


def check_reproducibility():
    import part_c.run as engine
    old_out, old_state = engine.OUT, dict(engine.STATE)
    expected=next(r for r in json.loads((OUT/"search_results.json").read_text())
                  if (r["method"],r["query"],r["attribution"],r["k"],r["mode"],r["control"])==
                  ("gradient",0,"ISM",5,"only_top","attribution"))
    expected_l=next(r for r in json.loads((OUT/"ledidi_runs.json").read_text()) if r["query"]==0 and r["restart"]==0)
    try:
        with tempfile.TemporaryDirectory() as temp:
            engine.OUT=Path(temp)
            shutil.copy(OUT/"query_attributions.npz",engine.OUT/"query_attributions.npz")
            engine.worker_init()
            fresh=engine.search(("gradient",0,"ISM",5,"only_top","attribution"))
            ledidi=engine.ledidi_task((0,0))
            assert fresh["sequences"]==expected["sequences"]
            assert ledidi["seq"]==expected_l["seq"]
    finally:
        engine.OUT=old_out
        engine.STATE.clear()
        engine.STATE.update(old_state)
    (OUT/"determinism_check.json").write_text(json.dumps(dict(passed=True, query=0,
        gradient="uncached candidate identical",ledidi="uncached candidate identical"),indent=2)+"\n")


def exhaustive_top5():
    _, q, x, cnn, _ = setup()
    a = np.load(OUT/"query_attributions.npz")
    grid = np.indices((4,)*5).reshape(5, -1).T
    rows = []
    for i, qi in enumerate(q.test_index):
        for attr in ["ISM", "DeepLIFT", "Random"]:
            pos = ranking(a[attr][i], qi)[:5] if attr != "Random" else np.random.default_rng(200000+int(qi)+5).choice(WIN, 5, replace=False)
            candidates = np.repeat(x[i:i+1], len(grid), axis=0)
            candidates[:, pos] = grid
            scores = prob(cnn, candidates)
            rows.append(dict(query=int(qi), attribution=attr, n_assignments=len(scores),
                             positive_assignments=int((scores>=.5).sum()), max_probability=float(scores.max()),
                             flip_exists=bool((scores>=.5).any())))
    pd.DataFrame(rows).to_csv(OUT/"top5_exhaustive_check.csv", index=False)
    print("Exhaustive top-5 verification (4^5=1024 legal assignments per set) saved.")


def verify():
    _, q, x, cnn, cnn2 = setup()
    settings = json.loads((OUT/"settings.json").read_text())
    for f, digest in settings["sha256"].items():
        assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest() == digest, f"A/B input changed: {f}"
    a = np.load(OUT/"query_attributions.npz")
    assert np.array_equal(a["query_ids"], q.test_index)
    assert np.array_equal(a["sequences"], x)
    assert max(abs(a["completeness_residual"])) < 1e-4
    rows = json.loads((OUT/"search_results.json").read_text())
    assert len(rows) == 1170
    keys = [(r["method"], r["query"], r["attribution"], r["k"], r["mode"], r["control"]) for r in rows]
    assert len(set(keys)) == len(keys)
    original = dict(zip(q.test_index, q.seq))
    predictions = []
    for r in rows:
        assert set(r["allowed"]).issubset(set(WIN))
        i = int(np.flatnonzero(a["query_ids"] == r["query"])[0])
        if r["mode"] != "unrestricted":
            top = set(ranking(a[r["attribution"]][i], r["query"])[:r["k"]])
            if r["control"] == "random":
                top = set(np.random.default_rng(200000+r["query"]+r["k"]).choice(WIN,r["k"],replace=False))
            expected = top if r["mode"] == "only_top" else set(WIN)-top
            assert set(r["allowed"]) == expected
        for s, p in zip(r["sequences"], r["probabilities"]):
            edits = {j for j,(b,c) in enumerate(zip(original[r["query"]], s)) if b!=c}
            assert len(s)==101 and set(s).issubset(set("ACGT"))
            assert edits.issubset(set(r["allowed"]))
            predictions.append((s,p))
        expected = {s for s,p in zip(r["sequences"],r["probabilities"]) if p>=.5 and s!=original[r["query"]]}
        assert set(r["valid_sequences"]) == expected
        assert r["n_valid"]==len(expected) and r["success"]==bool(expected)
    if predictions:
        assert np.max(np.abs(prob(cnn,to_ints([s for s,p in predictions]))-[p for s,p in predictions]))<1e-5
    ledidi = pd.read_csv(OUT/"ledidi_candidates.csv")
    assert len(ledidi)==120
    assert set(ledidi["query"])==set(q.test_index)
    assert np.max(np.abs(prob(cnn,to_ints(ledidi.seq.tolist()))-ledidi.p1))<1e-5
    assert np.max(np.abs(prob(cnn2,to_ints(ledidi.seq.tolist()))-ledidi.p2))<1e-5
    for r in ledidi.itertuples():
        assert r.orig==original[r.query]
        assert all(b==c or j in WIN for j,(b,c) in enumerate(zip(r.orig,r.seq)))
    o=pd.read_csv(OUT/"overlap_per_cf.csv")
    assert np.allclose(o.random_precision,o.edits/41)
    assert ((o.precision>=0)&(o.precision<=1)).all()
    source=pd.read_csv(ROOT/"e3_results/counterfactuals_tier0.csv").set_index(["method","query","cf"])
    for r in o.itertuples():
        c=source.loc[(r.method,r.query,r.cf)]
        i=int(np.flatnonzero(a["query_ids"]==r.query)[0])
        top=set(ranking(a[r.attribution][i],r.query)[:r.k])
        edits={j for j,(b,e) in enumerate(zip(c.orig,c.seq)) if b!=e}
        assert abs(r.precision-len(edits & top)/r.k)<1e-12
        assert abs(r.edit_precision-len(edits & top)/len(edits))<1e-12
    checks = pd.read_csv(OUT/"top5_exhaustive_check.csv")
    # A successful constrained search must agree with exhaustive existence.
    for r in rows:
        if r["mode"]=="only_top" and r["k"]==5 and r["success"]:
            attr=r["attribution"] if r["control"]=="attribution" else "Random"
            assert checks[(checks["query"]==r["query"])&(checks.attribution==attr)].flip_exists.item()
    check_reproducibility()
    result=dict(passed=True, n_queries=30, e4_searches=len(rows), ledidi_restarts=len(ledidi),
                source_hashes="unchanged", checks=["E3 query identity and predictions", "DeepLIFT completeness",
                "1170 unique search conditions", "every frozen-position constraint", "saved target probabilities",
                "unique-valid counts", "Ledidi source and transfer predictions", "matched random overlap",
                "overlap recomputed against the source E3 edits", "exhaustive top-5 consistency",
                "independent uncached gradient and Ledidi reruns reproduced candidates"])
    (OUT/"validation.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    exhaustive_top5()
    verify()
