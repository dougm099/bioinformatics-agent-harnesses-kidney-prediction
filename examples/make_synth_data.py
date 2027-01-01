"""Generate tiny SYNTHETIC dev/test CSVs for harness demos and tests.

Not real GEO data — just the same shape (sample_id, gene_sig, noise,
label) with label probability driven by gene_sig, so a gene_sig scorer
lands at AUROC ~0.85. Lets the full loop run end-to-end before the real
GSE15296/GSE14346 matrices are staged.
"""
import csv
import math
import random
import sys
from pathlib import Path


def make(path: Path, n: int, seed: int) -> None:
    rng = random.Random(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "gene_sig", "noise", "label"])
        for i in range(n):
            sig = rng.gauss(0, 1)
            p = 1 / (1 + math.exp(-1.6 * sig))
            label = 1 if rng.random() < p else 0
            w.writerow([f"S{i:03d}", round(sig, 4), round(rng.gauss(0, 1), 4), label])


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
    make(out / "dev" / "dev.csv", 120, seed=7)
    make(out / "test" / "test.csv", 120, seed=99)
    print(f"wrote {out}/dev/dev.csv and {out}/test/test.csv (synthetic)")
