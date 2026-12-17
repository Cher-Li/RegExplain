# RegExplain: nucleotide-level attributions and counterfactual sequences (COMP 565, Fall 2026)

ISM and DeepLIFT attributions and DiCE / greedy / Ledidi counterfactuals for CNNs that predict
transcription-factor binding from 101 bp of DNA. Tier 0 is a GATA1 simulation with known ground
truth; Tier 1 is real CTCF ChIP-seq peaks in K562 (supplied by the instructor).
Full task description: `COMP565_Fall2026_Course_Project_RegExplain.pdf`.

## Repository contents

| Path                                                    | Purpose                                                                                                            |
| ------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| `simulate_tier0.py`                                     | Generates the Tier 0 data (GATA1 motif planted in background DNA); checks information content and PWM-scan ceiling |
| `565RegExplain_E1.ipynb`                                | E1: trains and evaluates the CNNs (Tier 0 seeds 565 and 566, Tier 1 seeds 565 and 566)                             |
| `565RegExplain_E2.ipynb`                                | E2: ISM versus DeepLIFT on 200 positive Tier 0 test sequences                                                      |
| `565RegExplain_E3.ipynb`                                | E3: DiCE gradient, DiCE genetic and greedy counterfactuals (Tier 0 and the Tier 1 transfer check)                  |
| `565RegExplain_E4.ipynb`, `part_c/`, `README_Part_C.md` | E4 (edit-attribution overlap, necessity/sufficiency) and the Ledidi extension; see `README_Part_C.md`              |
| `tier1_loader.py`, `build_tier1.py`                     | Instructor files. `build_tier1.py` is only used for its `dinuc_shuffle` helper                                     |
| `requirements.txt`, `requirements-part-c.txt`           | Pinned versions (see Setup)                                                                                        |
| `Part_C_Report.md`                                      | Part C report section                                                                                              |

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt notebook ipykernel
python -m ipykernel install --user --name regexplain --display-name "Python (RegExplain)"
```

E1 to E3 use `requirements.txt` (the instructor's pins: torch 2.14.1, captum 0.9.0, dice-ml 0.12,
memelite 0.5.0, numpy 2.4.4, pandas 3.0.2, scikit-learn 1.8.0). E4 and Ledidi were run in a separate
environment, `requirements-part-c.txt` (Python 3.12; adds ledidi and tangermeme, and uses
numpy 2.3.5 / pandas 2.2.3), so create a second venv for Part C:

```bash
python3.12 -m venv .venv-partc && source .venv-partc/bin/activate
python -m pip install -r requirements-part-c.txt
```

Place the three Tier 1 files (`tier1_CTCF_K562.npz`, `.meme`, `.json`) next to
`tier1_loader.py`. The E1 notebook can also download them from the course repository.

## Reproduce, in order

Run each notebook top to bottom (kernel "Python (RegExplain)"), in this order. Each one reads the
previous one's output folder.

1. **Tier 0 data (standalone check).**
   ```bash
   python simulate_tier0.py --seed 565 --out tier0_data
   python simulate_tier0.py --seed 566 --out tier0_data
   ```
   Prints the motif information content (8.54 bits) and PWM-scan ceiling (about 0.95).
   The E1 notebook uses the same simulation and writes its own `data.npz` per model.
2. **E1:** run `565RegExplain_E1.ipynb`. Writes `e1_results/tier{0,1}_seed{565,566}/`
   (model weights, test predictions, calibration bins, filter logos) and `e1_results/metrics.csv`.
3. **E2:** run `565RegExplain_E2.ipynb`. Needs `e1_results/tier0_seed565/` and `build_tier1.py`
   (for `dinuc_shuffle`). Writes `e2_results/` (motif AUPRC, agreement, deletion curves, reference
   sensitivity, attribution logo, `settings.json`).
4. **E3:** run `565RegExplain_E3.ipynb` with `N_QUERIES = 30` (use 2 only as a smoke test and
   discard the outputs). Needs `e1_results/`. Writes `e3_results/`. Keep `fimo_worker.py` (written by
   the notebook) in the same folder. Counterfactuals are cached in `e3_results/raw_*.json`; delete
   that folder to regenerate (about 45 minutes for both tiers).
5. **E4 and Ledidi (Part C):** in the Part C environment, follow `README_Part_C.md`:
   ```bash
   python -m part_c.run all --workers 4 --random-controls
   python -m part_c.summarize
   python -m part_c.verify
   ```
   Then open `565RegExplain_E4.ipynb`. Needs `e1_results/` and `e3_results/`. Writes `e4_results/`.

## Which output feeds which report item

| Report item                                                                   | Source                                                                                   |
| ----------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| Model AUROC/AUPRC, calibration, first-layer logos                             | `e1_results/metrics.csv`, `e1_results/*/`                                                |
| Motif AUPRC, agreement, deletion AUC, reference sensitivity, attribution logo | `e2_results/` (`pooled_auprc.csv`, `summary.csv`, `*.png`)                               |
| Section 7.2 counterfactual table, alignments, sparsity vs motif plot          | `e3_results/summary_tier0.csv`, `alignments_tier0.txt`, `sparsity_vs_motif_tier0.png`    |
| Tier 1 motif creation and transferability                                     | `e3_results/summary_tier1.csv`                                                           |
| Edit-attribution overlap, necessity/sufficiency                               | `e4_results/overlap_summary.csv`, `constraint_summary.csv` and the matching `.png` files |
| Ledidi comparison                                                             | `e4_results/extension_comparison.csv`, `ledidi_comparison.png`                           |

## Random seeds

| Seed                           | Used for                                                                                                                                                                                                                 |
| ------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 565                            | Tier 0 Model 1: dataset, CNN initialization, batch order. Tier 1 Model 1: initialization, batch order. E2 sample of 200 positives; E2 shuffled references. E3 query selection (Tier 0 and Tier 1) and alignment examples |
| 566                            | Tier 0 Model 2 (independent dataset and initialization) and Tier 1 Model 2, used for transferability. E2 random-score control; E2 deletion backgrounds                                                                   |
| 567                            | E2 attribution tie-breaker                                                                                                                                                                                               |
| 568                            | E2 deletion random ordering                                                                                                                                                                                              |
| 569                            | E2 randomly chosen example logo                                                                                                                                                                                          |
| 570                            | E2 bootstrap intervals                                                                                                                                                                                                   |
| 0                              | E3 bootstrap intervals and random-edit baseline (default arguments)                                                                                                                                                      |
| see `e4_results/settings.json` | E4 tie-breaking and the four Ledidi restarts                                                                                                                                                                             |

Both Tier 1 models train on the same supplied data, so their seeds change only initialization and
batch order. DiCE's genetic method cannot be seeded, so its counterfactuals vary between runs; the
ones used in the report are cached in `e3_results/raw_*.json`.

## Notes and caveats

- Results can differ slightly on other hardware, even with fixed seeds (E1 was run on CPU, Python 3.13).
- The Tier 0 matrix that generates the data is the one FIMO scans with, so Tier 0 motif creation is
  not an independent check. The Tier 1 CTCF matrix (JASPAR MA0139.2) is.
- Part C timing comparisons with E3 are not a controlled benchmark (different environments).

## Contributions

Cher Li: revised E2 and completed E3.
Jiaduo Xing: Part C, i.e. E4 and the Ledidi extension.
Yifei Wu: E1 and E2
