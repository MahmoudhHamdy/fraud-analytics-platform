"""
Stage 6 - one self-contained HTML file with hand-written SVG charts.

No JavaScript and no CDN: bank mail filters strip scripts, and a report that
needs the internet to draw itself is not a report. Hover text uses SVG <title>;
every chart also has a data table underneath, so no number depends on hovering.
"""
from html import escape
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "outputs"
NAMES = {"ATO": "Account takeover", "MULE": "Money mules", "CARDTEST": "Card testing",
         "APP": "APP scam", "RAT": "Remote access trojan"}
# viewBox widths match the rendered card widths. A small viewBox stretched over a
# wide card magnifies its text along with its bars.
HALF, FULL = 540, 1130


def money(v):
    if abs(v) >= 1e6:
        return f"£{v / 1e6:.2f}M"
    return f"£{v / 1e3:.0f}K" if abs(v) >= 1e4 else f"£{v:,.0f}"


def pct(v, d=0):
    return f"{100 * v:.{d}f}%"


def nice_ticks(top, n=4):
    raw = top / n
    mag = 10 ** np.floor(np.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    return np.arange(0, top + step * .001, step)


def txt(x, y, s, cls="lab", anchor="start"):
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" text-anchor="{anchor}">{escape(str(s))}</text>'


def svg(w, h, body, label):
    return (f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{escape(label)}">'
            + "".join(body) + "</svg>")


def legend(items):
    return '<div class="legend">' + "".join(
        f'<span><i style="background:var({c})"></i>{escape(n)}</span>' for n, c in items) + "</div>"


def table(df):
    head = "".join(f"<th>{escape(c)}</th>" for c in df.columns)
    rows = "".join("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in r) + "</tr>"
                   for r in df.itertuples(index=False))
    return f'<details><summary>Show data</summary><div class="scroll"><table><tr>{head}</tr>{rows}</table></div></details>'


def hbars(labels, series, fmt, w=HALF, left=150, xmax=None, label=""):
    """Horizontal bars. series: [(name, values, css colour)]."""
    k, bar = len(series), 15 if len(series) > 1 else 18
    band = k * bar + (k - 1) * 2 + 14
    h = band * len(labels) + 30
    # Extend the range 20% past the longest bar so value labels are never clipped.
    top = xmax or max(max(v) for _, v, _ in series) * 1.2
    right = 14 if xmax is None else 48
    sx = lambda v: left + (w - left - right) * v / top
    out = []
    for t in nice_ticks(top):
        out += [f'<line x1="{sx(t):.1f}" x2="{sx(t):.1f}" y1="4" y2="{h - 24}" class="grid"/>',
                txt(sx(t), h - 8, fmt(t), "tick", "middle")]
    for i, lab in enumerate(labels):
        y0 = 8 + i * band
        out.append(txt(left - 8, y0 + (band - 14) / 2 + 4, lab, "lab", "end"))
        for j, (name, vals, col) in enumerate(series):
            y, x1 = y0 + j * (bar + 2), max(sx(vals[i]), left + 1)
            r = min(4, x1 - left)
            out.append(f'<path d="M{left},{y} H{x1 - r:.1f} Q{x1:.1f},{y} {x1:.1f},{y + r} '
                       f'V{y + bar - r} Q{x1:.1f},{y + bar} {x1 - r:.1f},{y + bar} H{left} Z" '
                       f'fill="var({col})"><title>{escape(lab)} - {escape(name)}: {fmt(vals[i])}</title></path>')
            out.append(txt(x1 + 5, y + bar - 3.5, fmt(vals[i]), "val"))
    out.append(f'<line x1="{left}" x2="{left}" y1="4" y2="{h - 24}" class="axis"/>')
    return svg(w, h, out, label)


def hour_columns(rate, n, base, w=HALF, h=250):
    left, bottom = 42, h - 40
    top = max(rate) * 1.15
    sy = lambda v: bottom - (bottom - 14) * v / top
    bw = (w - left - 10) / 24
    out = []
    for t in nice_ticks(top):
        out += [f'<line x1="{left}" x2="{w - 10}" y1="{sy(t):.1f}" y2="{sy(t):.1f}" class="grid"/>',
                txt(left - 6, sy(t) + 4, pct(t), "tick", "end")]
    for i, v in enumerate(rate):
        x = left + i * bw + 2
        out.append(f'<path d="M{x:.1f},{bottom} V{sy(v) + 3:.1f} q0,-3 3,-3 h{bw - 10:.1f} q3,0 3,3 '
                   f'V{bottom} Z" fill="var(--c1)"><title>{i:02d}:00 - {pct(v, 1)} of {n[i]:,} payments</title></path>')
        if i % 3 == 0:
            out.append(txt(x + bw / 2 - 2, bottom + 16, f"{i:02d}", "tick", "middle"))
    out.append(f'<line x1="{left}" x2="{w - 10}" y1="{sy(base):.1f}" y2="{sy(base):.1f}" class="ref"/>')
    out.append(txt(w - 12, sy(base) - 7, f"All-day average {pct(base, 1)}", "val", "end"))
    out.append(txt((left + w) / 2, h - 6, "Hour of day", "tick", "middle"))
    return svg(w, h, out, "Fraud rate by hour of day")


def budget_curve(sc, rules, w=FULL, h=330):
    """Recall and precision are both percentages, so they share one axis fairly."""
    left, right, bottom, top_y = 48, 120, h - 44, 28
    y = sc.sort_values("model_score", ascending=False, kind="stable")["is_fraud"].to_numpy()
    xs = np.arange(25, 2001, 25)
    cum = np.cumsum(y)
    rec, prec = cum[xs - 1] / y.sum(), cum[xs - 1] / xs
    sx = lambda v: left + (w - left - right) * v / 2000
    sy = lambda v: bottom - (bottom - top_y) * v
    out = []
    for t in np.arange(0, 1.01, .25):
        out += [f'<line x1="{left}" x2="{w - right}" y1="{sy(t):.1f}" y2="{sy(t):.1f}" class="grid"/>',
                txt(left - 8, sy(t) + 4, pct(t), "tick", "end")]
    for t in range(0, 2001, 250):
        out.append(txt(sx(t), bottom + 18, f"{t:,}", "tick", "middle"))
    out.append(txt((left + w - right) / 2, h - 6, "Alerts reviewed in the test period", "tick", "middle"))
    n0 = rules["alerts"]
    out.append(f'<line x1="{sx(n0):.1f}" x2="{sx(n0):.1f}" y1="{top_y}" y2="{bottom}" class="ref"/>')
    for vals, col, name in [(rec, "--c1", "Model recall"), (prec, "--c3", "Model precision")]:
        pts = " ".join(f"{sx(a):.1f},{sy(b):.1f}" for a, b in zip(xs, vals))
        out.append(f'<polyline points="{pts}" fill="none" stroke="var({col})" stroke-width="2" stroke-linejoin="round"/>')
        out.append(txt(sx(2000) + 8, sy(vals[-1]) + 4, f"{name.split()[1].title()} {pct(vals[-1])}", "val"))
        for a in (250, 500, 1000):
            i = list(xs).index(a)
            out.append(f'<circle cx="{sx(a):.1f}" cy="{sy(vals[i]):.1f}" r="5" class="dot" fill="var({col})">'
                       f"<title>{a:,} alerts - {name} {pct(vals[i])}</title></circle>")
            dy = -11 if col == "--c3" else 19
            # At 250 alerts the curves are far apart; at 1,000 recall is on top.
            if a == 1000:
                dy = -11 if col == "--c1" else 19
            out.append(txt(sx(a), sy(vals[i]) + dy, pct(vals[i]), "val", "middle"))
    out.append(f'<circle cx="{sx(n0):.1f}" cy="{sy(rules["recall"]):.1f}" r="6" class="dot" fill="var(--c2)">'
               f'<title>Rules: {n0:,.0f} alerts, recall {pct(rules["recall"])}</title></circle>')
    out.append(txt(sx(n0) + 11, sy(rules["recall"]) + 4,
                   f'Rules recall {pct(rules["recall"])} at {n0:,.0f} alerts', "val"))
    return svg(w, h, out, "Model recall and precision by number of alerts reviewed")


def card(title, sub, body, wide=False):
    return (f'<section class="card{" wide" if wide else ""}"><h2>{escape(title)}</h2>'
            f'<p class="sub">{escape(sub)}</p>{body}</section>')


CSS = """
:root{--bg:#f4f6f9;--card:#fff;--ink:#1a2230;--mut:#5b6675;--line:#e3e8ee;--axis:#aab4c0;
--c1:#257de0;--c2:#f47230;--c3:#00b894;--c4:#f2a600;--c5:#ee7fac;--bad:#c0392b;color-scheme:light}
@media(prefers-color-scheme:dark){:root{--bg:#12141a;--card:#1b1e24;--ink:#e8ebf0;--mut:#a3adba;
--line:#2c313a;--axis:#55606e;--c4:#d08e00;--c5:#dc6596;--bad:#ff8a7a;color-scheme:dark}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1220px;margin:0 auto;padding:28px 20px 48px}h1{font-size:26px;margin:0 0 4px}
h2{font-size:17px;margin:0}.sub{color:var(--mut);font-size:13.5px;margin:2px 0 12px}
.note{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 14px;font-size:13.5px;margin:14px 0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:16px 0}
.tile,.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px 18px}
.tile b{display:block;font-size:25px;font-weight:650;line-height:1.25}.tile span,.tile small{color:var(--mut);font-size:13px;display:block}
.grid2{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}.wide{grid-column:1/-1}
@media(max-width:860px){.grid2{grid-template-columns:minmax(0,1fr)}}
svg{width:100%;height:auto;display:block}.grid{stroke:var(--line)}.axis{stroke:var(--axis)}
.ref{stroke:var(--mut);stroke-width:1.5;stroke-dasharray:6 4}.dot{stroke:var(--card);stroke-width:2}
text{font-family:inherit;fill:var(--ink);font-size:12.5px}.tick{fill:var(--mut);font-size:11.5px}.val{font-weight:600;font-size:12px}
.legend{display:flex;gap:16px;flex-wrap:wrap;font-size:13px;color:var(--mut);margin:0 0 6px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
th{text-align:left;color:var(--mut);font-weight:600;border-bottom:1px solid var(--axis);padding:6px 8px;white-space:nowrap}
td{padding:6px 8px;border-bottom:1px solid var(--line);vertical-align:top}.r{text-align:right;white-space:nowrap}
.nw{white-space:nowrap}.fr{color:var(--bad);font-weight:600}
details{margin-top:8px;font-size:13px}summary{cursor:pointer;color:var(--mut)}
"""


def main():
    tx = pd.read_csv(DATA / "transactions.csv", parse_dates=["transaction_time"])
    sc = pd.read_csv(OUT / "model_scores.csv", parse_dates=["transaction_time"])
    typ = pd.read_csv(OUT / "recall_by_typology.csv")
    perf = pd.read_csv(OUT / "rule_performance.csv")
    alerts = pd.read_csv(OUT / "rule_alerts.csv")
    order = pd.read_csv(OUT / "queue_ordering.csv")
    trade = pd.read_csv(OUT / "app_tradeoff.csv")
    m = json.loads((OUT / "model_metrics.json").read_text(encoding="utf-8"))
    rules, model = m["comparison"]["rules"], m["comparison"]["model_same_alerts"]
    fraud = tx[tx["is_fraud"] == 1]

    tiles = [("Transactions, 90 days", f"{len(tx):,}", f"{fraud.shape[0]:,} fraudulent ({pct(len(fraud) / len(tx), 1)})"),
             ("Fraud value", money(fraud["amount"].sum()), f"{pct(fraud['amount'].sum() / tx['amount'].sum(), 1)} of all value"),
             ("Rules recall", pct(rules["recall"]), f"{pct(rules['precision'])} precision, {rules['alerts']:,.0f} alerts"),
             ("Model recall", pct(model["recall"]), f"{pct(model['precision'])} precision, same alerts"),
             ("Model PR-AUC", f"{m['metrics']['gradient_boosting']['pr_auc']:.2f}", f"random guess scores {m['base_rate']:.2f}")]
    tiles = "".join(f"<div class='tile'><span>{a}</span><b>{b}</b><small>{c}</small></div>" for a, b, c in tiles)

    v = fraud.groupby("fraud_type")["amount"].agg(["size", "sum"]).sort_values("sum", ascending=False)
    ct = v.loc["CARDTEST"]
    c_value = card("Fraud value by typology",
                   f"Card testing is {pct(ct['size'] / v['size'].sum())} of cases but {pct(ct['sum'] / v['sum'].sum())} of value. Full 90 days.",
                   hbars([NAMES[i] for i in v.index], [("Value", v["sum"].tolist(), "--c1")], money, label="Fraud value by typology")
                   + table(pd.DataFrame({"Typology": [NAMES[i] for i in v.index], "Cases": v["size"],
                                         "Share of cases": [pct(x) for x in v["size"] / v["size"].sum()],
                                         "Value": [money(x) for x in v["sum"]],
                                         "Share of value": [pct(x) for x in v["sum"] / v["sum"].sum()]})))

    typ = typ.set_index("fraud_type").loc[v.index].reset_index()
    names = [NAMES[i] for i in typ["fraud_type"]]
    c_typ = card("Detection rate by typology",
                 f"Share of fraud cases caught in the test period, both at {rules['alerts']:,.0f} alerts.",
                 legend([("Rules", "--c2"), ("Model", "--c1")])
                 + hbars(names, [("Rules", typ["rules_recall"].tolist(), "--c2"),
                                 ("Model", typ["model_recall"].tolist(), "--c1")], pct, xmax=1.0,
                         label="Detection rate by typology")
                 + table(pd.DataFrame({"Typology": names, "Frauds in test": typ["frauds"],
                                       "Rules": typ["rules_recall"].map(pct), "Model": typ["model_recall"].map(pct),
                                       "Model at 500 alerts": typ["model_recall_500"].map(pct)})))

    bud = pd.read_csv(OUT / "alert_budget.csv")
    c_budget = card("What each extra alert buys",
                    f"Recall climbs quickly to about 1,000 alerts, then flattens while precision keeps falling. Test period, {m['test_frauds']:,} frauds.",
                    legend([("Model recall", "--c1"), ("Model precision", "--c3"), ("Rules, for comparison", "--c2")])
                    + budget_curve(sc, rules)
                    + table(pd.DataFrame({"Alerts": bud["alerts"], "Frauds caught": bud["frauds_caught"],
                                          "Precision": bud["precision"].map(pct), "Recall": bud["recall"].map(pct),
                                          "Value stopped": bud["value_stopped"].map(money)})), wide=True)

    t2 = trade[trade["alerts"].isin([500, 1000, 1500, 2000])]
    sep = m["app_vs_life_purchase"]["roc_auc"]
    c_app = card("Why APP scams resist detection",
                 f"Catching more APP scams means stopping genuine large purchases at the same rate. Asked to tell just these two apart, the model scores AUC {sep:.2f}, where 0.50 is a coin toss.",
                 legend([("APP scams caught", "--c5"), ("Genuine large purchases stopped", "--c4")])
                 + hbars([f"{n:,} alerts" for n in t2["alerts"]],
                         [("APP scams caught", t2["app_recall"].tolist(), "--c5"),
                          ("Genuine purchases stopped", t2["life_stop_rate"].tolist(), "--c4")],
                         pct, xmax=1.0, left=95, label="APP scams caught against genuine purchases stopped")
                 + table(pd.DataFrame({"Alerts": trade["alerts"], "APP caught": trade["app_caught"],
                                       "APP recall": trade["app_recall"].map(pct),
                                       "Genuine stopped": trade["life_purchases_stopped"],
                                       "Genuine stop rate": trade["life_stop_rate"].map(pct)})))

    hr = tx.groupby(tx["transaction_time"].dt.hour)["is_fraud"].agg(["mean", "size", "sum"]).reindex(range(24), fill_value=0)
    night = hr.loc[0:5, "sum"].sum() / hr["sum"].sum()
    c_hour = card("Fraud rate by hour",
                  f"Rates peak overnight because few genuine customers are awake, yet {pct(1 - night)} of fraud happens after 6am.",
                  hour_columns(hr["mean"].tolist(), hr["size"].tolist(), tx["is_fraud"].mean())
                  + table(pd.DataFrame({"Hour": [f"{i:02d}:00" for i in hr.index], "Payments": hr["size"],
                                        "Frauds": hr["sum"], "Rate": hr["mean"].map(lambda x: pct(x, 1))})))

    pr = perf.sort_values("precision", ascending=False)
    rn = [x[4:].replace("_", " ").capitalize() for x in pr["rule"]]
    c_rules = card("Rule precision ranking",
                   "Of the payments each rule flags, the share that are fraud. Full 90 days. Card testing, collector and robotic-session rules can raise an alert alone; the rest need corroboration.",
                   hbars(rn, [("Precision", pr["precision"].tolist(), "--c1")], pct, w=FULL, left=190, label="Rule precision")
                   + table(pd.DataFrame({"Rule": rn, "Weight": pr["weight"], "Alerts": pr["alerts"],
                                         "Precision": pr["precision"].map(pct), "Recall": pr["recall"].map(pct),
                                         "Only this rule": pr["unique_frauds"]})), wide=True)

    # Expected loss, not score: score order sends analysts to the cheapest crime.
    q = sc.assign(expected_loss=sc["model_score"] * sc["amount"])
    q["score_rank"] = q["model_score"].rank(ascending=False, method="first").astype(int)
    q = q.nlargest(20, "expected_loss").merge(alerts[["transaction_id", "reasons"]], on="transaction_id", how="left")
    body = "".join(
        f"<tr><td class='r'>{i}</td><td class='nw'>{r.transaction_id}</td>"
        f"<td class='nw'>{r.transaction_time:%d %b %H:%M}</td><td class='nw'>{r.customer_id}</td>"
        f"<td class='r'>£{r.amount:,.0f}</td><td class='r'>{r.model_score:.2f}</td>"
        f"<td class='r'><b>£{r.expected_loss:,.0f}</b></td><td class='r'>{r.score_rank:,}</td>"
        f"<td>{escape(r.reasons) if isinstance(r.reasons, str) else 'Model only; no rule alert'}</td>"
        + (f"<td class='nw fr'>{NAMES[r.fraud_type]}</td>" if r.is_fraud else "<td class='nw'>Genuine</td>") + "</tr>"
        for i, r in enumerate(q.itertuples(), 1))
    o = order[order["alerts"] == 250].iloc[0]
    c_queue = card("Analyst review queue",
                   f"Ranked by expected loss (score x amount). Over 250 reviews this order stops {money(o['value_by_expected_loss'])}, against {money(o['value_by_score'])} when ranked by score alone.",
                   "<div class='scroll'><table><tr><th class='r'>#</th><th>Transaction</th><th>Time</th><th>Customer</th>"
                   "<th class='r'>Amount</th><th class='r'>Score</th><th class='r'>Expected loss</th><th class='r'>Rank by score</th>"
                   f"<th>Why the rules flagged it</th><th>Truth (synthetic label)</th></tr>{body}</table></div>", wide=True)

    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Fraud analytics dashboard</title>
<style>{CSS}</style></head><body><main><h1>Fraud analytics dashboard</h1>
<p class="sub">Simulated digital bank, {tx['transaction_time'].min():%d %b} to {tx['transaction_time'].max():%d %b %Y}. Model trained up to {m['cut']}, tested on everything after.</p>
<div class="note"><b>Synthetic data.</b> Absolute figures are optimistic by construction. The comparisons are what transfers: rules against model, cases against value, and which fraud resists detection.</div>
<div class="tiles">{tiles}</div><div class="grid2">{c_value}{c_typ}{c_budget}{c_app}{c_hour}{c_rules}{c_queue}</div>
</main></body></html>"""
    path = OUT / "dashboard.html"
    path.write_text(html, encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size / 1024:.0f} KB, no scripts, no external requests)")


if __name__ == "__main__":
    main()
