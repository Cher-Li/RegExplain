"""Isolate memelite/numba from the PyTorch process, as in E3."""
import sys
import pandas as pd
from memelite import fimo

if __name__ == "__main__":
    motif, fasta, output = sys.argv[1:]
    results = fimo(motif, fasta, threshold=1e-2, reverse_complement=False)
    pd.concat(results if isinstance(results, list) else [results], ignore_index=True).to_csv(output, index=False)
