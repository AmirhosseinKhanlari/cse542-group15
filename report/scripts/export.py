"""Create a self-contained Overleaf ZIP from the main report's referenced graphics."""
import re
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
tex = (root / "main.tex").read_text()
graphics = re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", tex)
assets = ["main.tex", "usenix2019_v3.sty", *graphics]
assert len(assets) == len(set(assets))
for name in assets:
    assert (root / name).is_file(), name
target = root / "report-overleaf-corrected-20261210.zip"
if target.exists():
    raise SystemExit(f"{target.name} already exists; choose another destination or remove it explicitly")
with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED) as z:
    for name in assets:
        z.write(root / name, name)
with zipfile.ZipFile(target) as z:
    assert set(z.namelist()) == set(assets)
    assert z.testzip() is None
print(f"Created {target.name} with {len(assets)} source assets (bibliography is inline).")
