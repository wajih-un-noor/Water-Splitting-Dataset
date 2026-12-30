"""HER overpotential screening app. Runs a small web page on this computer only.

    python app.py            then open http://127.0.0.1:8000
"""
import html, sys, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
import joblib
import numpy as np
import pandas as pd
from features import featurize, parse_composition, METALS
from final_model import distance, FAR, MIN_PAPERS

PORT = 8000
path = Path(__file__).resolve().parent / "outputs_final" / "model.joblib"
if not path.exists():
    sys.exit("Model not found. Run: python ml/clean.py, then python ml/final_model.py")
B = joblib.load(path)
R = B["report"]


def predict(composition, cls="HEA", medium="alkaline", conc=1.0, substrate="not reported", loading=np.nan):
    metals = {k: v for k, v in parse_composition(composition).items() if k in METALS and v > 0}
    if not metals:
        raise ValueError("No metal was recognised. Write element symbols, for example FeCoNiCrMn or Fe40Ni60.")
    row = featurize(composition, cls, medium, conc, 0, np.nan, substrate, "", loading)
    X = pd.get_dummies(pd.DataFrame([row]), columns=["class", "medium", "substrate"], dtype=float)
    z = B["model"].predict(X.reindex(columns=B["cols"], fill_value=0))[0]
    frac = np.array([[metals.get(m, 0) for m in METALS]], float)
    frac /= frac.sum()
    dist = distance(frac, B["fractions"])[0]
    value = float(np.expm1(z))
    low, high = max(float(np.expm1(z - B["q"])), 0), float(np.expm1(z + B["q"]))
    warns = []
    rare = [m for m in metals if B["papers"][m] < MIN_PAPERS]
    if rare:
        warns.append(f"Very little training data contains {', '.join(rare)}.")
    if dist.min() > FAR:
        warns.append("No material with a similar composition is in the training data.")
    if value > 150:
        warns.append("Predictions above 150 mV are much less reliable: the model often misses poor catalysts.")
    if medium == "neutral":
        warns.append("There is very little data for neutral electrolytes.")
    t = B["table"].assign(distance=dist)
    t["order"] = t.distance + 0.25 * (t.medium != medium)
    similar = t.sort_values("order").head(5)
    share = ", ".join(f"{k} {100 * v / sum(metals.values()):.0f}%" for k, v in metals.items())
    return dict(value=value, low=low, high=high, warnings=warns, similar=similar, read_as=share)


def select(name, options, current):
    items = "".join(f'<option{" selected" if o == current else ""}>{html.escape(o)}</option>' for o in options)
    return f'<select name="{name}">{items}</select>'


def number(text, label, default):
    """A form value as a number of zero or more; empty means the default."""
    if not text:
        return default
    try:
        value = float(text)
    except ValueError:
        value = -1.0
    if not 0 <= value < float("inf"):
        raise ValueError(f"{label} must be a number, zero or more.")
    return value


def page(q):
    g = lambda k, d="": q.get(k, [d])[0].strip()
    comp, cls, medium = g("composition"), g("cls", "HEA"), g("medium", "alkaline")
    sub, conc, loading = g("substrate", "not reported"), g("conc", "1"), g("loading")
    e = html.escape
    result = ""
    if comp:
        try:
            r = predict(comp, cls, medium, number(conc, "Concentration", 1.0), sub, number(loading, "Loading", np.nan))
            warns = "".join(f"<li>{e(w)}</li>" for w in r["warnings"])
            rows = "".join(f"<tr><td>{e(str(a['Catalyst / Material']))}</td><td>{a['eta@10 (mV)']:g}</td><td>{e(str(a.medium))}</td>"
                           f"<td>{100 * (1 - a.distance):.0f}%</td><td>{e(str(a.DOI))}</td></tr>" for _, a in r["similar"].iterrows())
            result = f"""<section><p>Composition read as: <b>{e(r['read_as'])}</b></p>
<p class=big>{r['value']:.0f} mV</p><p>Likely range (about 80%): <b>{r['low']:.0f} to {r['high']:.0f} mV</b>. Lower is better.</p>
{f'<ul class=warn>{warns}</ul>' if warns else '<p>No warnings. This is still an estimate, not a measurement.</p>'}
<h3>Closest measured materials</h3><table><tr><th>Material</th><th>Measured (mV)</th><th>Electrolyte</th><th>Same metals</th><th>Source DOI</th></tr>{rows}</table></section>"""
        except ValueError as x:
            result = f'<section class=warn>{e(str(x))}</section>'
    return f"""<!doctype html><meta charset=utf-8><title>HER overpotential screening</title>
<style>body{{font:16px system-ui,sans-serif;max-width:860px;margin:2em auto;padding:0 1em;color:#1b1b1b}}
label{{display:inline-block;margin:0 1em .8em 0}}input,select,button{{font:inherit;padding:.3em}}
.big{{font-size:2.6em;margin:.2em 0;font-weight:600}}.warn{{background:#fff3cd;padding:.8em 2em;border-radius:6px}}
table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{border-bottom:1px solid #ddd;padding:.35em;text-align:left}}
small{{color:#555}}</style>
<h1>HER overpotential at 10 mA/cm&sup2;</h1>
<form><label>Composition<br><input name=composition size=34 value="{e(comp)}" placeholder="e.g. Fe20Co20Ni20Mo20Cr20" required></label><br>
<label>Class<br>{select("cls", B["classes"], cls)}</label><label>Electrolyte<br>{select("medium", ["alkaline", "acidic", "neutral"], medium)}</label>
<label>Concentration (M)<br><input name=conc size=6 type=number step=any min=0 value="{e(conc)}"></label>
<label>Substrate<br>{select("substrate", B["substrates"], sub)}</label>
<label>Loading (mg/cm&sup2;, optional)<br><input name=loading size=8 type=number step=any min=0 value="{e(loading)}"></label>
<button>Predict</button></form>{result}
<hr><small>Screening tool only. Trained on {R['rows']} published results from {R['publications']} publications.
Average error on unseen publications: {R['MAE']:.0f} mV (half of predictions within about {R['median_error']:.0f} mV);
guessing gives {R['guess_MAE']:.0f} mV. The shown range held the true value {100 * R['range_actual']:.0f}% of the time in testing.
It does not predict OER or other parameters.</small>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlparse(self.path)
        if url.path != "/":
            return self.send_error(404)
        body = page(parse_qs(url.query)).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    for port in range(PORT, PORT + 10):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            continue
    else:
        sys.exit(f"Ports {PORT} to {PORT + 9} are all in use. Close another local server and try again.")
    url = f"http://127.0.0.1:{port}"
    print(f"Open {url} and keep this window open while you use it (Ctrl+C stops it).", flush=True)
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
