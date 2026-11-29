"""Tables, figures, and a short report section for Part C's saved experiments."""
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .run import ROOT, OUT, METHODS, ATTRS, setup, save_json, provenance
from .e3_helpers import prob, to_ints, hamming, gc, diversity

COLORS = {"gradient": "#3874B4", "genetic": "#D58A28", "greedy": "#438C67", "ledidi": "#9467BD"}


def interval(values):
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(565)
    draws = rng.choice(x, (2000, len(x)), replace=True).mean(1)
    return float(x.mean()), *np.quantile(draws, [.025, .975]).tolist()


def aggregate_overlap():
    d = pd.read_csv(OUT / "overlap_per_cf.csv")
    # Average each query first: CFs from one query are correlated.
    q = d.groupby(["method", "attribution", "k", "query"])[["precision", "random_precision", "edit_precision", "random_edit_precision"]].mean().reset_index()
    q["excess"] = q.precision - q.random_precision
    q.to_csv(OUT / "overlap_per_query.csv", index=False)
    rows = []
    for (method, attr, k), g in q.groupby(["method", "attribution", "k"]):
        mean, low, high = interval(g.excess)
        rows.append(dict(method=method, attribution=attr, k=k, n_queries=len(g),
                         precision=g.precision.mean(), random_precision=g.random_precision.mean(),
                         excess=mean, excess_ci_low=low, excess_ci_high=high,
                         edit_precision=g.edit_precision.mean(), random_edit_precision=g.random_edit_precision.mean()))
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "overlap_summary.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, layout="constrained")
    for ax, k in zip(axes, [5, 10]):
        for offset, attr in zip([-.18, .18], ATTRS):
            g = summary[(summary.k == k) & (summary.attribution == attr)].set_index("method").loc[METHODS]
            x = np.arange(3) + offset
            ax.bar(x, g.precision, width=.32, label=attr, alpha=.85)
            ax.scatter(x, g.random_precision, marker="_", s=220, color="black", zorder=3)
        ax.set(xticks=np.arange(3), xticklabels=METHODS, ylim=(0, 1), title=f"Top {k} positions", ylabel="Precision@k (query mean)")
        ax.grid(axis="y", alpha=.2)
    axes[0].legend()
    fig.suptitle("E4: edits overlapping important original-input positions\nBlack marks: exact expectation for random edits with matching edit count", fontsize=11)
    fig.savefig(OUT / "overlap.png", dpi=180)
    plt.close(fig)
    return summary


def aggregate_constraints():
    files = sorted((OUT / "searches").glob("*.json"))
    raw = [json.loads(p.read_text()) for p in files]
    if not raw and (OUT / "search_results.json").exists():
        raw = json.loads((OUT / "search_results.json").read_text())
    keys = [(r["method"], r["query"], r["attribution"], r["k"], r["mode"], r["control"]) for r in raw]
    assert len(keys) == len(set(keys)), "Duplicate E4 conditions"
    assert len(raw) == 1170, f"Expected 1170 searches (30 x 3 x 13), found {len(raw)}"
    save_json(OUT / "search_results.json", raw)
    table = pd.DataFrame([{k: v for k, v in r.items() if k not in ["allowed", "sequences", "probabilities", "valid_sequences"]} for r in raw])
    table.to_csv(OUT / "constraint_per_query.csv", index=False)
    base = table[table["mode"] == "unrestricted"].set_index(["method", "query"])
    rows = []
    for (method, attr, k, control), g in table[table["mode"] != "unrestricted"].groupby(["method", "attribution", "k", "control"]):
        restricted = g[g["mode"] == "only_top"].set_index("query")
        frozen = g[g["mode"] == "freeze_top"].set_index("query")
        assert len(restricted) == len(frozen) == 30
        b = base.loc[method].loc[frozen.index]
        eligible = b.success.astype(bool)
        destroyed = (~frozen.loc[eligible, "success"].astype(bool)).astype(float)
        need, nlo, nhi = interval(restricted.success.astype(float))
        suff, slo, shi = interval(destroyed)
        rows.append(dict(method=method, attribution=attr, k=k, control=control,
                         n=30, unrestricted_successes=int(eligible.sum()),
                         only_top_successes=int(restricted.success.sum()), necessity=need,
                         necessity_ci_low=nlo, necessity_ci_high=nhi,
                         freeze_top_successes=int(frozen.success.sum()), sufficiency=suff,
                         sufficiency_ci_low=slo, sufficiency_ci_high=shi,
                         initialization_failures=int((g.status == "initialization_budget_exhausted").sum())))
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "constraint_summary.csv", index=False)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), sharey=True, layout="constrained")
    for col, method in enumerate(METHODS):
        for ax, metric, title in [(axes[0, col], "necessity", "Only top-k editable: query success"),
                                  (axes[1, col], "sufficiency", "Top-k frozen: loss of query success")]:
            for attr, marker in zip(ATTRS, ["o", "s"]):
                g = s[(s.method == method) & (s.attribution == attr) & (s.control == "attribution")].sort_values("k")
                ax.plot(g.k, g[metric], marker=marker, label=attr)
                ax.fill_between(g.k, g[f"{metric}_ci_low"], g[f"{metric}_ci_high"], alpha=.1)
            g = s[(s.method == method) & (s.control == "random")].sort_values("k")
            ax.plot(g.k, g[metric], "--", color="grey", marker="x", label="Random positions")
            ax.set(xticks=[5, 10], ylim=(-.04, 1.04), xlabel="k positions", title=method)
            ax.grid(alpha=.2)
    axes[0, 0].set_ylabel("Only top-k editable\nFraction of queries with a valid CF")
    axes[1, 0].set_ylabel("Top-k frozen\nFraction of unrestricted successes lost")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("E4: fresh constrained searches (bands: query bootstrap 95% intervals)", fontsize=12)
    fig.savefig(OUT / "necessity_sufficiency.png", dpi=180)
    plt.close(fig)
    return s


def fimo(strings):
    """Use the same memelite parameters and worker isolation as E3."""
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        fa, csv = Path(td)/"sequences.fa", Path(td)/"hits.csv"
        fa.write_text("".join(f">s{i}\n{s}\n" for i, s in enumerate(strings)))
        subprocess.run([sys.executable, "-m", "part_c.fimo_worker", str(ROOT/"e3_results/tier0_GATA1.meme"),
                        str(fa), str(csv)], check=True, cwd=ROOT)
        hits = pd.read_csv(csv)
    hits["seq"] = hits.sequence_name.str[1:].astype(int)
    return hits


def aggregate_ledidi():
    records = [json.loads(p.read_text()) for p in sorted((OUT/"ledidi_runs").glob("*.json"))]
    if not records and (OUT/"ledidi_runs.json").exists():
        records = json.loads((OUT/"ledidi_runs.json").read_text())
    assert len(records) == 120, f"Expected 120 Ledidi restarts, found {len(records)}"
    save_json(OUT/"ledidi_runs.json", records)
    d = pd.DataFrame(records).sort_values(["query", "restart"])
    d["method"], d["cf"] = "ledidi", d.restart
    d["valid"], d["transfers"] = d.p1 >= .5, d.p2 >= .5
    d["d_H"] = [hamming(a, b) for a, b in zip(d.orig, d.seq)]
    d["norm_dH"], d["proximity"] = d.d_H/101, 1-d.d_H/101
    d["dGC"] = [gc(s)-gc(o) for s, o in zip(d.seq, d.orig)]
    strings = sorted(set(d.orig) | set(d.seq))
    ix = {s: i for i, s in enumerate(strings)}
    pd.DataFrame({"seq_id": range(len(strings)), "sequence": strings,
                  "is_original": [s in set(d.orig) for s in strings]}).to_csv(OUT/"ledidi_scanned_sequences.csv", index=False)
    hits = fimo(strings)
    hits.to_csv(OUT/"ledidi_fimo_hits.csv", index=False)
    pcol = next(c for c in hits if c.lower().replace("_", "-") in ["p-value", "pvalue"])
    sig = hits[hits[pcol] <= 1e-4]
    originals_with_hit = set(sig.seq) & {ix[s] for s in d.orig}
    save_json(OUT/"motif_scan_info.json", dict(original_queries=30, originals_with_significant_hit=len(originals_with_hit),
                                             threshold=1e-4, forward_strand_only=True))
    sites = {i: set(zip(g.start, g.strand)) for i, g in sig.groupby("seq")}
    best = hits.groupby("seq")[pcol].min().to_dict()
    d["created"] = [bool(sites.get(ix[s], set())-sites.get(ix[o], set())) for s, o in zip(d.seq, d.orig)]
    d["log10p_drop"] = [np.log10(best.get(ix[o], .01))-np.log10(best.get(ix[s], .01)) for s, o in zip(d.seq, d.orig)]
    d["duplicate"] = d.duplicated(["query", "seq"])
    d.to_csv(OUT/"ledidi_candidates.csv", index=False)
    unique = d[~d.duplicate & (d.seq != d.orig)].copy()
    unique.to_csv(OUT/"ledidi_counterfactuals.csv", index=False)
    baseline = pd.read_csv(ROOT/"e3_results/counterfactuals_tier0.csv")
    combined = pd.concat([baseline, unique], ignore_index=True)
    combined.to_csv(OUT/"extension_comparison_per_cf.csv", index=False)
    rows = []
    raw_b = json.loads((ROOT/"e3_results/raw_tier0.json").read_text())
    for method in METHODS+["ledidi"]:
        g = combined[(combined.method == method) & combined.valid]
        divs = [diversity(q) for _, q in g.groupby("query")]
        counts = g.groupby("query").size().reindex(d["query"].unique(), fill_value=0)
        secs = d.groupby("query").seconds.sum().to_numpy() if method == "ledidi" else np.array([v[method]["sec"] for v in raw_b.values()])
        creation = interval(g.groupby("query").created.mean())
        transfer = interval(g.groupby("query").transfers.mean())
        rows.append(dict(method=method, requested=120, unique_valid=len(g), validity=len(g)/120,
                         queries_with_valid=int((counts>0).sum()), median_edits=g.d_H.median(),
                         edits_q1=g.d_H.quantile(.25), edits_q3=g.d_H.quantile(.75),
                         normalized_distance=g.norm_dH.median(), proximity=g.proximity.median(),
                         gc_median=g.dGC.median(), gc_q1=g.dGC.quantile(.25), gc_q3=g.dGC.quantile(.75),
                         diversity=np.nanmean(divs), diversity_queries=int(np.isfinite(divs).sum()), motif_creation=g.created.mean(),
                         transferability=g.transfers.mean(), query_mean_creation=creation[0],
                         query_creation_ci_low=creation[1], query_creation_ci_high=creation[2],
                         query_mean_transfer=transfer[0], query_transfer_ci_low=transfer[1], query_transfer_ci_high=transfer[2],
                         log10p_drop_median=g.log10p_drop.median(), seconds_per_query_median=np.median(secs)))
    s = pd.DataFrame(rows)
    s.to_csv(OUT/"extension_comparison.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
    for ax, col, label in zip(axes, ["median_edits", "motif_creation", "validity"],
                             ["Median substitutions", "New motif rate among valid CFs", "Unique valid CFs / 120 requested"]):
        ax.bar(s.method, s[col], color=[COLORS[m] for m in s.method])
        ax.set(title=label)
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=.2)
        if col != "median_edits": ax.set_ylim(0, 1.05)
    fig.suptitle("Ledidi extension: same 30 E3 inputs, same 41-bp window", fontsize=12)
    fig.savefig(OUT/"ledidi_comparison.png", dpi=180)
    plt.close(fig)
    # Fixed randomly chosen input, no selection by motif creation or success.
    query = int(np.random.default_rng(565).choice(sorted(d["query"].unique())))
    texts = [f"Randomly selected E3 query: test_index={query}; positions are zero-based."]
    for r in d[d["query"] == query].itertuples():
        edits = "".join("^" if a != b else " " for a,b in zip(r.orig, r.seq))
        texts += [f"restart={r.restart}, p1={r.p1:.4f}, p2={r.p2:.4f}, edits={r.d_H}, new motif={r.created}, duplicate={r.duplicate}",
                  "original "+r.orig, "Ledidi   "+r.seq, "edits    "+edits]
        new = sites.get(ix[r.seq], set())-sites.get(ix[r.orig], set())
        for start, strand in sorted(new):
            texts.append(f"new FIMO hit: start={start}, strand={strand}")
    (OUT/"ledidi_alignment.txt").write_text("\n".join(texts)+"\n")
    return s


def report(overlap, constraints, extension):
    def pc(x): return f"{100*x:.1f}%"
    o = overlap[(overlap.k == 5) & (overlap.attribution == "ISM")].set_index("method")
    s = constraints[constraints.control == "attribution"]
    l = extension.set_index("method").loc["ledidi"]
    g = extension.set_index("method").loc["gradient"]
    exact = pd.read_csv(OUT/"top5_exhaustive_check.csv").groupby("attribution").flip_exists.sum()
    search_dependence = ""
    if (s[s.method == "gradient"].sufficiency > 0).any() and (s[s.method != "gradient"].sufficiency == 0).all():
        search_dependence = "The gradient method's nonzero freeze-failure rate was not shared by genetic or greedy on the same frozen sets. This is evidence of search dependence, rather than evidence that those positions are indispensable."
    report = f"""# Part C: E4 and Ledidi extension

## Methods

We used the same 30 negative Tier 0 test inputs, seed-565 CNN, independent seed-566 transfer model, and 41-bp editable window (positions 30–70, zero-based) as E3. E2 explained positive inputs, so we recomputed ISM and DeepLIFT for the E3 inputs rather than matching arrays by row. ISM was the mean original-minus-mutant probability over the three substitutions. DeepLIFT used Captum Rescale and averaged attribution maps over ten separate dinucleotide-shuffled references, matching E2. We ranked absolute per-position scores on the original input within the editable window, with seeded tie-breaking.

For overlap, precision@k was the fraction of the top-k positions included in a valid counterfactual's edit set, for k=5 and 10. We report each method's matched random-edit expectation, d_H/41. This control preserves the number of edited positions. We first averaged counterfactuals within each input, then averaged inputs. We also saved the alternative edit-set denominator, |edits intersect top-k|/|edits|, to make the definition explicit. Bootstrap intervals resample inputs, not individual counterfactuals.

We followed the project's operational definitions for necessity and sufficiency. For necessity, we reran each of the three searches with only the top-k positions editable. For sufficiency, we froze the top-k positions and reran search in the remaining window. Necessity is the fraction of inputs yielding at least one unique valid counterfactual. Sufficiency is the fraction of successful unrestricted inputs for which freezing removes all valid counterfactuals. We ran fresh unrestricted controls with the same budgets and seeds as the constrained searches, plus matched-size random position sets. Each E4 search requested one counterfactual, because the endpoint was query success rather than diversity. Gradient searches used 100 minimum and 500 maximum iterations in every E4 condition. Genetic searches used 100 generations, retaining E3's objective and KD initialization. We bounded its random-initialization fallback, which otherwise has an unbounded positive-only loop: all 4^5 assignments for five editable positions, or 8,192 random assignments for larger sets. Exhausted initializations are recorded separately. Unsuccessful searches therefore measure failure within the search budget, not proof that no counterfactual exists.

For the extension, we ran Ledidi 2.2.0 with the same model, inputs and window. Before running, we expected its explicit edit penalty to reduce substitutions compared with DiCE gradient, with possible costs to validity or diversity. We used four independently seeded restarts, BCE to target probability 1, edit penalty weight 0.01, batch size 8, at most 1,000 iterations and early stopping after 100 non-improving iterations. We took the first returned candidate from each restart without filtering by validity or motif score. Duplicates were removed for the valid-yield denominator of 120 requested alternatives. Motifs were evaluated independently with memelite at p <= 10^-4, on the forward strand as in the Tier 0 simulation and E3. Neither FIMO nor the transfer model participated in optimization.

## Results

For top-5 ISM positions, mean overlap precision was {o.loc['gradient','precision']:.3f} for DiCE gradient (matched random {o.loc['gradient','random_precision']:.3f}), {o.loc['genetic','precision']:.3f} for genetic (random {o.loc['genetic','random_precision']:.3f}), and {o.loc['greedy','precision']:.3f} for greedy (random {o.loc['greedy','random_precision']:.3f}). The full comparison includes both attribution methods and both k values. A high raw overlap for a dense edit set does not establish that search identifies particularly important positions; its excess over the matched control is the relevant comparison.

"""
    for method in METHODS:
        rows = s[(s.method == method) & (s.k == 5)].set_index("attribution")
        report += f"The fresh unrestricted {method} search succeeded for {int(rows.loc['ISM','unrestricted_successes'])}/30 inputs. Allowing only the top-5 ISM or DeepLIFT positions gave query success rates of {pc(rows.loc['ISM','necessity'])} and {pc(rows.loc['DeepLIFT','necessity'])}. Freezing those positions removed all valid counterfactuals for {pc(rows.loc['ISM','sufficiency'])} and {pc(rows.loc['DeepLIFT','sufficiency'])} of successful unrestricted inputs, respectively. "
    report += f"An independent exhaustive check of all 1,024 assignments per five-position set found that flips exist for {int(exact['ISM'])}/30 ISM sets, {int(exact['DeepLIFT'])}/30 DeepLIFT sets, and {int(exact['Random'])}/30 matched random sets. This separates reachability from optimizer success for k=5. "
    report += f"""

Ledidi returned {int(l.unique_valid)} unique valid counterfactuals out of 120 requested alternatives ({pc(l.validity)}). Among valid counterfactuals, the median edit count was {l.median_edits:g} (IQR {l.edits_q1:g}–{l.edits_q3:g}), motif creation was {pc(l.motif_creation)}, and transferability was {pc(l.transferability)}. DiCE gradient's corresponding E3 results were {g.median_edits:g} edits, {pc(g.motif_creation)} motif creation, and {pc(g.transferability)} transferability. Ledidi's diversity was {l.diversity:.1f} compared with {g.diversity:.1f} for gradient, and its unique-valid yield was {pc(l.validity)} compared with {pc(g.validity)}. The edit penalty therefore needs to be judged alongside the number and diversity of alternatives. Runtime for Ledidi was measured here, while the E3 timings came from the teammate's earlier environment, so those times are not a controlled speed benchmark.

## Discussion and limitations

The two constrained tests answer different questions. A high only-top success rate says that edits in a small attributed set can be enough for the search. A low freeze-top failure rate says that the search can find alternative edits elsewhere. These can occur together. We retain the assignment's necessity/sufficiency labels but interpret the actual interventions explicitly, rather than treating the labels as mathematical proofs of necessity. {search_dependence} DeepLIFT explains the current negative prediction, whereas a counterfactual can create a previously absent signal elsewhere; disagreement alone does not show that either method is wrong. ISM is based on the same single-substitution operation used by greedy, so stronger ISM–greedy overlap is partly expected from their construction.

We used only 30 input sequences, and counterfactuals from the same input are correlated. The query bootstrap reflects that clustering, but intervals are still limited by this sample size. Neither shared transfer across two CNNs nor a significant motif match establishes binding in cells. The Tier 0 generator and motif scan also share the same matrix. E3's separate Tier 1 check is needed for an independent curated motif evaluation. Ledidi's results describe one prespecified penalty and optimization budget; they do not establish an optimal trade-off or a universal winner. We made no claim that the returned edits are globally minimal.

Figures: `overlap.png`, `necessity_sufficiency.png`, `ledidi_comparison.png`. Numeric results and all search outcomes are in `e4_results/`.

## Contribution statement

Jiaduo Xing completed Part C: recomputing attributions for the E3 inputs, implementing and evaluating edit-attribution overlap and constrained E4 searches, running the Ledidi extension, and preparing the Part C figures, result tables and report text.
"""
    (ROOT/"Part_C_Report.md").write_text(report)


def main():
    setup()
    o = aggregate_overlap()
    s = aggregate_constraints()
    l = aggregate_ledidi()
    report(o, s, l)
    provenance()
    print("Part C tables, figures and report saved.")


if __name__ == "__main__":
    main()
