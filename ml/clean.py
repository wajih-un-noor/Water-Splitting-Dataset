"""DataSet.xlsx -> ml/outputs/data_clean.csv. The raw file is never modified."""
import re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "ml" / "outputs"


def electrolyte(text):
    s = str(text).lower() if pd.notna(text) else ""
    medium = ("mixed" if "koh / 0.5 m h2so4" in s else
              "acidic" if re.search("h2so4|hclo4|acid", s) else
              "neutral" if re.search("pbs|phosphate|natural seawater", s) and "koh" not in s else
              "alkaline" if re.search("koh|naoh|alkaline", s) else "not reported")
    m = re.search(r"(\d+\.?\d*)\s*m\s+(koh|naoh|h2so4|hclo4|pbs|phosphate)", s)
    conc = float(m[1]) if m else np.nan
    temp = re.search(r"(\d+)\s*c\)", s)
    return medium, conc, int(bool(re.search("seawater|nacl|saline", s))), float(temp[1]) if temp else np.nan


def substrate(text):
    s = str(text).lower() if pd.notna(text) else ""
    for label, rx in [("not reported", "^$"), ("Ni foam", r"ni(ckel)? ?(foam|felt|mesh)|^nf$"),
                      ("glassy carbon", "glassy|^gce|rde"), ("carbon cloth/paper", r"cloth|paper|fib(er|re) cloth|^cc$|^cf|wood"),
                      ("self-supported", "self|bulk|hea|geometric"), ("steel", "steel"), ("Cu", r"\bcu\b|copper"),
                      ("other metal/oxide", r"foil|\bti\b|fto|au|iron|co |nb:|ni\b|fe"),
                      ("carbon powder/nano", "carbon|cnt|graph|rgo|^c$|ketjen|hcs|vulcan")]:
        if re.search(rx, s):
            return label
    return "other"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_excel(ROOT / "DataSet.xlsx", sheet_name="DataSet")
    log = []

    parsed = d["Electrolyte"].map(electrolyte)
    d["medium"], d["conc_M"], d["seawater"], d["temperature_C"] = map(list, zip(*parsed))
    d["substrate_group"] = d["Substrate / support"].map(substrate)
    junk = r"(?i)review|comparison|table|compiled|cited|benchmark"
    d["secondary_source"] = (d["Synthesis method"].astype(str) + d["Stability (h / % retention)"].astype(str)).str.contains(junk)
    d["DOI"] = d["DOI / link"].str.strip().str.lower()

    # duplicates: same catalyst, reaction, medium and identical results (keep the first occurrence)
    key = d["Catalyst / Material"].str.lower().str.replace(r"[\s\-_()]|\(lit\.\)", "", regex=True)
    cols = ["eta@10 (mV)", "Tafel slope (mV dec-1)", "Cell voltage @10 (V, overall)"]
    has = d[cols].notna().any(axis=1)
    dup = d.assign(k=key).duplicated(["k", "Reaction", "medium"] + cols) & has
    for _, r in d[dup].iterrows():
        log.append((r["Serial No."], r["Paper No."], r["Catalyst / Material"], "removed: duplicate result"))
    d = d[~dup]

    d.to_csv(OUT / "data_clean.csv", index=False)
    pd.DataFrame(log, columns=["Serial No.", "Paper No.", "Catalyst", "Action"]).to_csv(OUT / "cleaning_log.csv", index=False)
    print(f"{len(d)} rows kept, {int(dup.sum())} duplicates removed")
    print(d.substrate_group.value_counts().to_dict())
    print(d.medium.value_counts().to_dict())


if __name__ == "__main__":
    main()
