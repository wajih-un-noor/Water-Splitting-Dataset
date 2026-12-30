"""HER overpotential at 10 mA cm-2 in alkaline media, by material class. Run: python3 figures/make_figure.py"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
d = pd.read_excel(ROOT / "DataSet.xlsx", sheet_name="DataSet")
y = "eta@10 (mV)"
alkaline = d.Electrolyte.astype(str).str.contains("KOH|NaOH|alkaline", case=False) & \
    ~d.Electrolyte.astype(str).str.contains("H2SO4|HClO4|acid", case=False)
d = d[d.Reaction.eq("HER") & alkaline & d[y].notna()]
groups = sorted(((k, g[y]) for k, g in d.groupby("Material class") if len(g) >= 10), key=lambda t: -t[1].median())
fig, ax = plt.subplots(figsize=(9, 0.5 * len(groups) + 1.5))
ax.boxplot([g for _, g in groups], vert=False, showfliers=False)
ax.set_yticklabels([f"{k} (n = {len(g)})" for k, g in groups])
ax.set_xlabel("Overpotential at 10 mA cm$^{-2}$ (mV), lower is better")
ax.set_title("HER in alkaline electrolytes, literature values")
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(ROOT / "figures" / "her_eta10_by_class.png", dpi=200)
