"""Verify source checksums, figure mappings and TeX references without private evidence."""
import csv
import hashlib
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "report"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_manifest(directory):
    for line in (directory / "SHA256SUMS").read_text().splitlines():
        expected, rel = line.split(None, 1)
        assert sha(directory / rel.lstrip("*")) == expected, rel


def main():
    check_manifest(ROOT / "docs/reviews/independent-numerical-20261204")
    check_manifest(ROOT / "docs/research/adaptive-psi-trace-screen/evidence")
    for line in (REPORT / "data/SHA256SUMS").read_text().splitlines():
        expected, rel = line.split(None, 1)
        assert sha(ROOT / rel.lstrip("*")) == expected, rel
    with (ROOT / "docs/reviews/independent-numerical-20261204/figure_values.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert {r["figure"] for r in rows} >= {"R1 retraining", "R2 retrieval", "R3 memory frontier", "R4 familiarity"}
    r2 = [r for r in rows if r["figure"] == "R2 retrieval" and r["x"] == "5000000"]
    assert len(r2) == 20
    assert len([r for r in rows if r["figure"] == "R1 retraining"]) == 15
    assert len([r for r in rows if r["figure"] == "R3 memory frontier"]) == 25
    assert len([r for r in rows if r["figure"] == "R4 familiarity"]) == 7
    for r in rows:
        if r["figure"] in ("R1 retraining", "R2 retrieval", "R3 memory frontier", "R4 familiarity"):
            assert (ROOT / r["source"]).is_file(), r["source"]
    tex = (REPORT / "main.tex").read_text()
    files = re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", tex)
    assert len(files) == 5, files
    for name in files:
        assert (REPORT / name).is_file(), name
    definitions = re.findall(r"\\label\{([^}]+)\}", tex)
    references = re.findall(r"\\(?:ref|eqref|pageref)\{([^}]+)\}", tex)
    assert len(definitions) == len(set(definitions)), "duplicate labels"
    assert set(references) <= set(definitions), sorted(set(references) - set(definitions))
    keys = set(re.findall(r"@\w+\s*\{\s*([^,\s]+)", tex))
    cited = {x.strip() for group in re.findall(r"\\cite(?:\[[^]]*\])?\{([^}]+)\}", tex) for x in group.split(",")}
    assert cited <= keys, sorted(cited - keys)
    with tempfile.TemporaryDirectory(prefix="report-figures-check-") as tmp:
        subprocess.run([sys.executable, str(REPORT / "scripts/figures.py"), "--out", tmp], cwd=ROOT,
                       env={**os.environ, "MPLCONFIGDIR": tmp}, check=True)
        names = [f"{name}.{ext}" for name in ("retrieval_tradeoff", "retraining_effect", "memory_frontier", "familiarity_gain")
                 for ext in ("pdf", "png")]
        names += [f"supplementary/{name}.{ext}" for name in ("retrieval_scaling", "alarm_attribution", "alarm_accumulation")
                  for ext in ("pdf", "png")]
        for name in names:
            assert sha(Path(tmp) / name) == sha(REPORT / "figures" / name), name
    print("Source manifests, reviewed mappings, 5 graphic references, labels, citations and 14 reproducible figures: OK")
    print("Run the compact numerical checker separately via `just verify`.")


if __name__ == "__main__":
    main()
