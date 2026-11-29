# Part C — Jiaduo Xing

E4 and a Ledidi extension using the saved A/B results from main commit
`bbeb1863cb6eca629ce84d0b76e850c54fa8d7d9`. Work is on `Jiaduo_Xing`.
The E1/E2/E3 notebooks, datasets, checkpoints and results are unchanged.

## Read the results

Open `565RegExplain_E4.ipynb` for the analysis, tables and plots.
`Part_C_Report.md` contains the methods, measured results, limitations and a
contribution paragraph to integrate into the group's report. It is a section
draft, not a replacement for the group's eight-page final PDF.

Files in `e4_results/`:

| File | Contents |
|---|---|
| `overlap_summary.csv`, `overlap.png` | ISM/DeepLIFT top-5/top-10 edit overlap, matching random controls |
| `constraint_summary.csv`, `necessity_sufficiency.png` | Fresh constrained searches for all three E3 methods |
| `constraint_per_query.csv`, `search_results.json` | Every query/condition, actual sequences, predictions, allowed positions, seeds and failures |
| `query_attributions.npz` | Attributions recomputed on the 30 E3 negative queries |
| `extension_comparison.csv`, `ledidi_comparison.png` | Ledidi versus the three E3 methods |
| `ledidi_candidates.csv`, `ledidi_runs.json` | All 120 independent restart candidates, including invalid/duplicate results |
| `ledidi_counterfactuals.csv`, `ledidi_fimo_hits.csv` | Deduplicated candidates and independent motif scans |
| `top5_exhaustive_check.csv` | All 1,024 assignments tested for each top-5/random set |
| `settings.json`, `validation.json` | Parameters, actual package versions, A/B input hashes and verification |

## Reproduce

From a checkout of this branch, with Python 3.12:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-part-c.txt
python -m part_c.run all --workers 4 --random-controls
python -m part_c.summarize
python -m part_c.verify
```

Existing raw results are reused. To run every optimization again, remove
`e4_results/search_results.json`, `e4_results/ledidi_runs.json` and the
`e4_results/searches/` and `e4_results/ledidi_runs/` recovery directories first.
Then run the same commands. Use `--workers 1` on a small machine.
`--limit 1` is available for smoke tests only; summary generation requires the
full 30-input experiment. Timing varies with CPU and concurrent workers.

To rebuild only the report tables and plots, run `python -m part_c.summarize`.
No retraining or regeneration of A/B results is needed.

## Experimental choices

- The E2 saved attribution arrays concern positive inputs. E4 uses E3's
  negative query IDs, so attributions are recomputed on those exact sequences.
- Rank absolute original-input attribution **within positions 30–70**. DeepLIFT
  averages maps over ten separate dinucleotide-shuffled references, matching
  E2's primary implementation. The ISM score uses E2's three-effect mean.
- Overlap precision@k is `|edits intersect top-k| / k`, with exact matched
  random expectation `number_of_edits / 41`. The alternative edit-set precision
  is also saved. Aggregate by query before calculating bootstrap intervals.
- E4 asks whether a query can flip, so each search requests **one** alternative.
  All gradient E4 conditions, including fresh unrestricted controls, use
  `min_iter=100, max_iter=500`. This is separate from E3's k=4 comparison.
  Genetic uses a 100-generation budget in every E4 condition and retains the E3 objective. The change
  to its initialization is a finite random fallback: enumerate 4^5 assignments
  when five positions are editable, otherwise sample 8,192 assignments. These
  are search-budget measurements, not global proofs of necessity.
- Report the assignment's operational definitions explicitly: only-top query
  success and the fraction of unrestricted successes lost after freezing top-k.
  The terminology in the handout is not standard logical necessity/sufficiency.
- Ledidi uses four independent restarts with the same 30 queries/window/model.
  Each returns its first candidate, without selecting candidates by motif or
  validity. Count duplicates/invalids against the 120 requested slots.
- We expected Ledidi's edit penalty to reduce edits relative to DiCE gradient,
  possibly reducing validity or diversity. The parameters were fixed before the
  full run; no motif/transfer score was optimized or used to select restarts.
- Motif scanning matches E3: memelite, forward strand for this forward-only
  Tier 0 generator, p <= 1e-4, with a new hit defined by a new (start, strand)
  site. p-value drops are censored at 1e-2, matching E3's loose scan.
- Diversity is averaged over queries with at least two unique valid alternatives; `diversity_queries` records that denominator.
- E3 runtime measurements came from the teammate's earlier environment; do not
  interpret comparisons with this run as a controlled runtime benchmark.
- An observed 100% motif/transfer rate describes this sample only. A degenerate
  bootstrap interval at 100% is not evidence of certainty on new inputs.

The extension is on Tier 0, where the same motif matrix generated the data;
the independent Tier 1 biological check remains in B's E3 results.
