"""
Interactive fraud console.

    python dash_app/app.py                      synthetic data, no download
    python dash_app/app.py --dataset paysim
    gunicorn --chdir dash_app app:server        FRAUD_DATASET selects the data

Overview describes the full dataset. The other three tabs use only the held-out
test period, because scores on training rows would flatter the model.
"""
import argparse
import json
import os
import sys

import dash
from dash import Dash, Input, Output, State, dash_table, dcc, html
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

import adapters
import icons
import model

BLUE, ORANGE, GREEN, AMBER, PINK = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
OUT = adapters.ROOT / "outputs"
RED, INK, MUTED, GRID = "#d64545", "#1a2230", "#5b6675", "#e6eaf0"
CASES_PER_HOUR = 12
NAMES = {"ATO": "Account takeover", "MULE": "Money mules", "CARDTEST": "Card testing",
         "APP": "APP scam", "RAT": "Remote access trojan"}

pio.templates["fraud"] = go.layout.Template(layout=dict(
    font=dict(family="system-ui, Segoe UI, Roboto, sans-serif", size=13, color=INK),
    paper_bgcolor="white", plot_bgcolor="white", margin=dict(l=60, r=24, t=16, b=48),
    colorway=[BLUE, ORANGE, GREEN, AMBER, PINK], bargap=.35, hoverlabel=dict(bgcolor="white"),
    xaxis=dict(gridcolor=GRID, zeroline=False, linecolor="#aab4c0", automargin=True),
    yaxis=dict(gridcolor=GRID, zeroline=False, automargin=True),
    legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0)))
pio.templates.default = "fraud"

PAGE = """<!DOCTYPE html><html lang="en"><head>{%metas%}<title>{%title%}</title>{%favicon%}{%css%}<style>
:root{--Dash-Fill-Interactive-Strong:#257de0!important}
body{margin:0;background:#f4f6f9;color:#1a2230;font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
.page{max-width:1240px;margin:0 auto;padding:24px 20px 48px}h1{font-size:25px;margin:0}h2{font-size:16.5px;margin:0}
.sub{color:#5b6675;font-size:13.5px;margin:2px 0 8px}.note,.warn{border-radius:10px;padding:9px 14px;font-size:13.5px;margin:10px 0}
.note{background:#fff;border:1px solid #e3e8ee}.warn{background:#fff4e0;border:1px solid #f2a600}
.card{background:#fff;border:1px solid #e3e8ee;border-radius:12px;padding:16px 18px;margin-top:14px;min-width:0}
.two{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));column-gap:14px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin-top:14px}
.tile{background:#fff;border:1px solid #e3e8ee;border-radius:12px;padding:12px 16px}
.tile b{display:block;font-size:23px;font-weight:650;line-height:1.3}.tile span,.tile small{display:block;color:#5b6675;font-size:13px}
.filters{display:grid;grid-template-columns:1.3fr 1.3fr 1fr 1fr;gap:18px;align-items:start}
.filters label{display:block;font-size:13px;color:#5b6675;margin-bottom:4px}
.filters input[type=number]{width:100%;box-sizing:border-box;padding:7px 9px;border:1px solid #c6ced8;border-radius:6px;font:inherit}
table.plain{border-collapse:collapse;width:100%;font-size:13.5px;font-variant-numeric:tabular-nums}
.plain th{text-align:left;color:#5b6675;font-weight:600;border-bottom:1px solid #aab4c0;padding:6px 8px}
.plain td{padding:6px 8px;border-bottom:1px solid #e6eaf0}
.five{grid-template-columns:repeat(5,minmax(0,1fr))}
@media(max-width:900px){.five{grid-template-columns:repeat(2,minmax(0,1fr))}.two,.filters{grid-template-columns:minmax(0,1fr)}}
.ic::before{content:"";display:inline-block;width:1em;height:1em;background:currentColor;flex:none;
-webkit-mask:var(--i) center/contain no-repeat;mask:var(--i) center/contain no-repeat}
.tile{position:relative}.tile .ic{position:absolute;top:12px;right:14px;font-size:19px;line-height:1;color:#257de0}
.tile .ic.good{color:#00876c}.tile .ic.bad{color:#d64545}.tile span:first-of-type{padding-right:26px}
.tab.ic{display:flex!important;align-items:center;justify-content:center;gap:8px;padding:16px 8px!important}.tab.ic::before{font-size:17px}
.insights{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:12px;margin-top:14px}
.insight{display:flex;gap:12px;background:#eaf2fd;border-radius:12px;padding:13px 15px;animation:rise .45s ease-out both}
.insight:nth-child(2){animation-delay:.08s}.insight:nth-child(3){animation-delay:.16s}.insight:nth-child(4){animation-delay:.24s}
.insight>.ic{font-size:22px;line-height:1;color:#1c62b5;margin-top:2px}
.insight b{display:block;font-weight:650;line-height:1.35}.insight div span{display:block;color:#465263;font-size:13.5px;line-height:1.45;margin-top:2px}
.live .insight{animation:none}
.play{display:inline-flex;align-items:center;gap:7px;font:inherit;font-size:13.5px;color:#1c62b5;background:#fff;border:1px solid #b9c9dc;
border-radius:8px;padding:6px 13px;margin:0 0 12px;cursor:pointer}.play:hover{background:#eaf2fd}
.play:focus-visible{outline:2px solid #257de0;outline-offset:2px}
.grow-x .bars .point path{animation:growx .65s cubic-bezier(.2,.7,.2,1) both;transform-box:fill-box;transform-origin:left}
.grow-y .bars .point path{animation:growy .65s cubic-bezier(.2,.7,.2,1) both;transform-box:fill-box;transform-origin:bottom}
.draw .scatterlayer{animation:draw .9s ease-out}
@keyframes rise{from{opacity:0;transform:translateY(8px)}}
@keyframes growx{from{transform:scaleX(0)}}@keyframes growy{from{transform:scaleY(0)}}
@keyframes draw{from{clip-path:inset(-10px 100% -10px -10px)}to{clip-path:inset(-10px -10px -10px -10px)}}
@media(prefers-reduced-motion:reduce){*,*::before{animation:none!important}}
/*icons*/</style></head><body>{%app_entry%}<footer>{%config%}{%scripts%}{%renderer%}</footer></body></html>""".replace("/*icons*/", icons.css())


def card(title, sub, *body):
    return html.Div([html.H2(title), html.P(sub, className="sub"), *body], className="card")


def icon(name, tone=""):
    return html.I(className=f"ic i-{name} {tone}".strip(), **{"aria-hidden": "true"})


def tile(label, value, foot="", pic=None, tone=""):
    return html.Div([html.Span(label), html.B(value), html.Small(foot),
                     *([icon(pic, tone)] if pic else [])], className="tile")


def insights(*items):
    """(icon, headline, explanation) each. The text is always computed from the
    data on screen, so it cannot drift from the charts below it."""
    return html.Div([html.Div([icon(i), html.Div([html.B(h), html.Span(t)])], className="insight")
                     for i, h, t in items], className="insights")


def graph(fig, height=300, **kw):
    fig.update_layout(height=height)
    return dcc.Graph(figure=fig, config={"displayModeBar": False}, **kw)


def plain_table(headers, rows):
    return html.Table([html.Tr([html.Th(h) for h in headers])]
                      + [html.Tr([html.Td(c) for c in r]) for r in rows], className="plain")


def share_text(v):
    """Rounding must not claim 100% while a case is still being missed."""
    return ">99%" if .995 <= v < 1 else f"{v:.0%}"


def status(recall):
    """Colour never stands alone: the word goes on the chart as well."""
    if recall >= .80:
        return GREEN, "good"
    return (AMBER, "partial") if recall >= .50 else (RED, "poor")


def create_app(dataset="synthetic", use_cache=True):
    full = adapters.load(dataset)
    test, info = model.score_dataset(full, dataset, use_cache)
    cur, features = full.attrs["currency"], full.attrs["features"]
    has_entity = full.attrs["has_entity"]
    group = "fraud_type" if "fraud_type" in full else "category"
    group_word = "typology" if group == "fraud_type" else "category"
    nice = lambda x: NAMES.get(x, str(x).replace("_", " "))

    def money(v):
        for size, unit in ((1e9, "B"), (1e6, "M"), (1e4, "K")):
            if abs(v) >= size:
                return f"{cur}{v / (1e3 if unit == 'K' else size):,.{0 if unit == 'K' else 2}f}{unit}"
        return f"{cur}{v:,.0f}"

    # Expected loss orders the work. By score alone, analysts would spend the day
    # on card-testing probes worth a few pounds each.
    test["expected_loss"] = test["score"] * test["amount"]
    by_score = test.sort_values("score", ascending=False, kind="stable")
    ys, amts, ss = (by_score[c].to_numpy() for c in ("is_fraud", "amount", "score"))
    grp = by_score[group].astype(str).to_numpy()
    cum = np.cumsum(ys)
    numeric = [c for c in features if pd.api.types.is_numeric_dtype(test[c])]
    pop_mean, pop_std = test[numeric].mean(), test[numeric].std()

    # ------------------------------------------------------------- overview
    def overview():
        fraud = full[full["is_fraud"] == 1]
        v = fraud.groupby(group)["amount"].agg(["sum", "size"]).sort_values("sum")
        f1 = go.Figure(go.Bar(
            y=[nice(i) for i in v.index], x=v["sum"], orientation="h", marker_color=BLUE,
            text=[money(x) for x in v["sum"]], textposition="outside", cliponaxis=False,
            customdata=v["size"], hovertemplate="%{y}<br>%{text} across %{customdata:,} cases<extra></extra>"))
        f1.update_yaxes(ticksuffix="  ")
        f1.update_xaxes(range=[0, v["sum"].max() * 1.2], tickprefix=cur, tickformat="~s",
                         nticks=4, tickangle=0)
        # Replay: the same bars at 13 points in time. The chart rests on the final
        # total, so anyone who never presses play still sees the full answer.
        t0, t1 = full["event_time"].min(), full["event_time"].max()
        stops = pd.date_range(t0, t1, periods=14)[1:]
        frames, running = [], None
        for stop in stops:
            running = fraud[fraud["event_time"] <= stop].groupby(group)["amount"].sum().reindex(v.index, fill_value=0)
            frames.append(go.Frame(name=f"{stop:%d %b}", data=[go.Bar(
                x=running, y=[nice(i) for i in v.index], text=[money(x) for x in running])]))
        f1.frames = frames
        run = dict(frame=dict(duration=550, redraw=True), transition=dict(duration=350), mode="immediate")
        f1.update_layout(
            margin=dict(b=95),
            updatemenus=[dict(type="buttons", direction="left", showactive=False, x=-.03, y=-.2, xanchor="right", yanchor="top",
                              pad=dict(t=0, r=0), bgcolor="white", bordercolor="#b9c9dc", font=dict(color="#1c62b5"),
                              buttons=[dict(label="\u25b6 Replay", method="animate", args=[None, {**run, "fromcurrent": False}])])],
            sliders=[dict(active=len(stops) - 1, x=0, len=1, y=-.17, yanchor="top", pad=dict(t=0, b=0),
                          currentvalue=dict(prefix="Total up to ", font=dict(size=13, color=MUTED), xanchor="right"),
                          ticklen=0, minorticklen=0, font=dict(color="rgba(0,0,0,0)", size=1),
                          steps=[dict(label=f.name, method="animate", args=[[f.name], run]) for f in frames])])

        span = full["event_time"].max() - full["event_time"].min()
        freq, unit = ("D", "day") if span > pd.Timedelta(days=5) else ("h", "hour")
        d = fraud.set_index("event_time")["amount"].resample(freq).sum()
        f2 = go.Figure(go.Scatter(x=d.index, y=d, mode="lines", line=dict(color=BLUE, width=2),
                                  hovertemplate="%{x|%d %b %H:%M}<br>" + cur + "%{y:,.0f}<extra></extra>"))
        f2.update_yaxes(tickprefix=cur, tickformat="~s", rangemode="tozero")

        # LOG-SPACE bins: amounts are log-normal, so equal-width linear bins put
        # nearly everything in the first one. Each class is a share of itself, or
        # the small fraud class would be invisible beside the genuine one.
        pos = full.loc[full["amount"] > 0, "amount"]
        lo, hi = max(pos.min(), pos.quantile(.0005)), pos.max()
        edges = np.geomspace(lo, hi * 1.001, 41)
        f3 = go.Figure()
        for flag, name, col, fill in ((0, "Genuine", BLUE, "rgba(37,125,224,.12)"),
                                      (1, "Fraud", ORANGE, "rgba(244,114,48,.12)")):
            n, _ = np.histogram(full.loc[full["is_fraud"] == flag, "amount"].clip(lower=lo), edges)
            f3.add_scatter(x=np.sqrt(edges[1:] * edges[:-1]), y=n / max(n.sum(), 1), name=name,
                           mode="lines", line=dict(color=col, width=2, shape="hvh"), fill="tozeroy",
                           fillcolor=fill, hovertemplate=name + "<br>around " + cur
                           + "%{x:,.0f}<br>%{y:.1%} of class<extra></extra>")
        f3.update_xaxes(type="log", tickprefix=cur, tickformat="~s", dtick=1, title="Amount (log scale)")
        f3.update_yaxes(tickformat=".0%", title="Share of class", rangemode="tozero")

        h = full.groupby(full["event_time"].dt.hour)["is_fraud"].agg(["mean", "size"]).reindex(range(24))
        base = full["is_fraud"].mean()
        f4 = go.Figure(go.Bar(x=h.index, y=h["mean"], marker_color=BLUE, customdata=h["size"],
                              hovertemplate="%{x}:00<br>%{y:.1%} of %{customdata:,} payments<extra></extra>"))
        f4.add_hline(y=base, line=dict(color=MUTED, width=1.5, dash="dash"),
                     annotation_text=f"average {base:.1%}", annotation_position="top right")
        f4.update_yaxes(tickformat=".0%")
        f4.update_xaxes(title="Hour of day", dtick=3)

        tot, fv = full["amount"].sum(), fraud["amount"].sum()
        big, common = v["sum"].idxmax(), v["size"].idxmax()
        says = [("money", f"{nice(big)}: {v['sum'][big] / fv:.0%} of losses, {v['size'][big] / len(fraud):.0%} of cases",
                 "Counting cases alone would hide where the money goes.")]
        if common != big:
            says.append(("card", f"{nice(common)}: {v['size'][common] / len(fraud):.0%} of cases, {v['sum'][common] / fv:.0%} of losses",
                         "The most frequent fraud is not the most expensive one."))
        if d.median() > 0:
            says.append(("trend", f"The worst {unit} cost {d.max() / d.median():.1f}x a typical one",
                         f"{money(d.max())} on {d.idxmax():%d %b}, against a median of {money(d.median())}."))
        late = full["event_time"].dt.hour < 6
        if late.any() and (~late).any():
            a, b = full.loc[late, "is_fraud"].mean(), full.loc[~late, "is_fraud"].mean()
            if b > 0 and a > b:
                says.append(("moon", f"A payment before 6am is {a / b:.1f}x as likely to be fraud",
                             f"{a:.1%} are fraud, against {b:.1%} for the rest of the day."))
        return html.Div([
            html.Div([
                tile("Transactions", f"{len(full):,}", f"{full['event_time'].min():%d %b %Y} to {full['event_time'].max():%d %b %Y}", "card"),
                tile("Fraud cases", f"{len(fraud):,}", f"{len(fraud) / len(full):.2%} of transactions", "alert"),
                tile("Fraud value", money(fv), f"{fv / tot:.1%} of all value", "money"),
                tile("Median fraud", f"{cur}{fraud['amount'].median():,.0f}", f"genuine: {cur}{full.loc[full['is_fraud'] == 0, 'amount'].median():,.0f}", "bars"),
                tile("Model PR-AUC", f"{info['pr_auc']:.2f}", f"random guess scores {info['base_rate']:.3f}", "target"),
            ], className="tiles"),
            insights(*says),
            html.Div([
                card(f"Fraud value by {group_word}", "Where the money goes, not where the cases are. Press replay to watch the losses build up.", graph(f1, 350)),
                card(f"Fraud value per {unit}", "Losses arrive in spikes, so a daily average understates a bad day.", graph(f2, 350, className="draw")),
                card("Amount distribution by class", "Each class is shown as a share of itself.", graph(f3, className="draw")),
                card("Fraud rate by hour", "A high overnight rate partly reflects how few genuine payments there are then.", graph(f4, className="grow-y")),
            ], className="two")])

    # ------------------------------------------------------------- queue
    cats = sorted(test["category"].unique())
    dmin, dmax = test["event_time"].min().date(), test["event_time"].max().date()
    COLS = [("transaction_id", "Transaction", 110), ("time", "Time", 130), ("entity_id", "Account", 110),
            ("category", "Category", 120), ("amount", "Amount", 110), ("score", "Risk score", 100),
            ("expected_loss", "Expected loss", 120), ("rank", "Rank by score", 120)]
    num = lambda spec: {"specifier": spec}

    def queue():
        columns = [dict(id=i, name=n) for i, n, _ in COLS]
        for c in columns:
            if c["id"] in ("amount", "expected_loss"):
                c.update(type="numeric", format={**num(",.2f")})
            elif c["id"] == "score":
                c.update(type="numeric", format=num(".3f"))
            elif c["id"] == "rank":
                c.update(type="numeric", format=num(","))
        return html.Div([
            html.Div(html.Div([
                html.Div([html.Label("Date range"), dcc.DatePickerRange(
                    id="q-dates", min_date_allowed=dmin, max_date_allowed=dmax, start_date=dmin,
                    end_date=dmax, display_format="D MMM YYYY")]),
                html.Div([html.Label("Category"), dcc.Dropdown(
                    cats, [], multi=True, id="q-cat", placeholder="All categories")]),
                html.Div([html.Label("Minimum risk score (0 to 1)"), dcc.Input(
                    id="q-score", type="number", min=0, max=1, step=.01, value=.05, debounce=True)]),
                html.Div([html.Label(f"Minimum amount{f' ({cur})' if cur else ''}"), dcc.Input(
                    id="q-amt", type="number", min=0, step=1, value=0, debounce=True)]),
            ], className="filters"), className="card"),
            card("Alert queue", "Ranked by expected loss (risk score x amount). Select a row to open the case.",
                 html.P(id="q-count", className="sub"),
                 dash_table.DataTable(
                     id="q-table", columns=columns, data=[], row_selectable="single", page_size=12,
                     sort_action="native", cell_selectable=True, style_table={"overflowX": "auto", "minWidth": "100%"},
                     # Explicit widths: with automatic ones the last column clips.
                     style_cell={"fontFamily": "system-ui, Segoe UI, Roboto, sans-serif", "fontSize": 13, "padding": "7px 10px",
                                 "textAlign": "left", "whiteSpace": "nowrap", "overflow": "hidden",
                                 "textOverflow": "ellipsis", "border": "none",
                                 "borderBottom": "1px solid #e6eaf0"},
                     style_cell_conditional=[{"if": {"column_id": i}, "width": w, "minWidth": w, "maxWidth": w + 60,
                                              **({"textAlign": "right"} if i in ("amount", "score", "expected_loss", "rank") else {})}
                                             for i, _, w in COLS],
                     style_header={"fontWeight": 600, "color": MUTED, "backgroundColor": "white",
                                   "border": "none", "borderBottom": "1px solid #aab4c0"})),
            html.Div(id="case")])

    def case_detail(i):
        r = test.loc[i]
        if has_entity:
            hist = full[full["entity_id"] == r["entity_id"]]
            others = hist[hist["transaction_id"] != r["transaction_id"]]["amount"]
            med = others.median() if len(others) else np.nan
            in_win = int((test["entity_id"] == r["entity_id"]).sum())
            account = [("Account's own median", f"{cur}{med:,.2f} ({r['amount'] / med:,.1f}x)" if med and med > 0 else "No other payments"),
                       ("Account's payments in the test window", f"{in_win:,}")]
        else:
            account = [("Account history", "Not available: this source has no account id")]
        truth = "Fraud" + (f": {nice(r['fraud_type'])}" if group == "fraud_type" else "") if r["is_fraud"] else "Genuine"
        facts = [("Transaction", r["transaction_id"]), ("Time", f"{r['event_time']:%d %b %Y %H:%M:%S}"),
                 ("Account", r["entity_id"]), ("Counterparty", r["counterparty_id"]),
                 ("Category", nice(r["category"])), ("Amount", f"{cur}{r['amount']:,.2f}"), *account,
                 ("Risk score", f"{r['score']:.3f}"), ("Expected loss", f"{cur}{r['expected_loss']:,.2f}"),
                 ("Ground truth", truth)]
        z = ((r[numeric].astype(float) - pop_mean) / pop_std.replace(0, np.nan)).dropna()
        z = z[z.abs() > 2.5].sort_values(key=np.abs, ascending=False).head(12)
        rows = []
        for f, zv in z.items():
            col = test[f].dropna()
            # Mid-rank, so a yes/no flag does not claim the 100th percentile.
            p = 100 * ((col < r[f]).mean() + .5 * (col == r[f]).mean())
            rows.append((f.replace("_", " "), f"{r[f]:,.2f}", f"{col.median():,.2f}", f"{zv:+.1f}", f"{p:.1f}"))
        odd = (plain_table(["Feature", "This payment", "Population median", "Std devs from mean", "Percentile"], rows)
               if rows else html.P("No single feature is unusual. The score comes from a combination of ordinary "
                                   "values, so contact the customer before drawing a conclusion."))
        says = [("money", f"{cur}{r['expected_loss']:,.0f} at risk",
                 f"A {r['score']:.0%} risk score on a payment of {cur}{r['amount']:,.0f}.")]
        if has_entity and med and med > 0:
            says.append(("people", f"{r['amount'] / med:,.1f}x this account's usual payment",
                         f"Its other payments have a median of {cur}{med:,.0f}."))
        if rows:
            says.append(("search", f"Most unusual: {rows[0][0]}",
                         f"{rows[0][1]} here, against a median of {rows[0][2]} across all payments."))
        return html.Div([insights(*says), html.Div([
            card(f"Case {r['transaction_id']}", "Transaction and account context.", plain_table(["Field", "Value"], facts)),
            card("What is unusual here", "Features more than 2.5 standard deviations from the population mean.", odd),
        ], className="two")])

    # ------------------------------------------------------------- simulator
    def simulator():
        marks = {v: f"{v}%" for v in (.05, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10)}
        return html.Div([
            card("How much can the team review?", "Share of payment volume sent to analysts, highest risk score first.",
                 html.Button("Play from 0.5% to 10%", id="s-play", className="play ic i-play", n_clicks=0),
                 dcc.Interval(id="s-tick", interval=1100, disabled=True),
                 dcc.Slider(id="s-pct", min=.05, max=10, step=.05, value=2, marks=marks, updatemode="drag",
                            tooltip={"placement": "bottom", "always_visible": True})),
            html.Div(id="s-insight", className="live"),
            html.Div(id="s-tiles", className="tiles five live"),
            html.Div([
                card("Precision and recall by review volume", "The dashed line marks the current setting.",
                     dcc.Graph(id="s-curve", config={"displayModeBar": False})),
                card("Outcome of this setting", "Every payment that is fraud or raises an alert.",
                     dcc.Graph(id="s-outcome", config={"displayModeBar": False})),
            ], className="two"),
            card(f"Recall by {group_word} at this threshold", "Good is 80% or more, partial 50% or more, poor below 50%.",
                 dcc.Graph(id="s-type", config={"displayModeBar": False}))])

    # ------------------------------------------------------------- model
    def model_tab():
        # Computed over the whole ranking, then thinned for drawing only.
        n = np.arange(1, len(ys) + 1)
        rec, prec = cum / max(cum[-1], 1), cum / n
        keep = np.unique(np.concatenate([np.arange(0, min(2000, len(n)), 5),
                                         np.linspace(0, len(n) - 1, 400).astype(int)]))
        f1 = go.Figure()
        f1.add_scatter(x=rec[keep], y=prec[keep], mode="lines", name="Model", line=dict(color=BLUE, width=2),
                       hovertemplate="Recall %{x:.0%}<br>Precision %{y:.0%}<extra></extra>")
        f1.add_scatter(x=[0, 1], y=[info["base_rate"]] * 2, mode="lines", name=f"Random guess ({info['base_rate']:.1%})",
                       line=dict(color=MUTED, width=1.5, dash="dash"), hoverinfo="skip")
        f1.update_xaxes(title="Recall", tickformat=".0%", range=[0, 1.01])
        f1.update_yaxes(title="Precision", tickformat=".0%", range=[0, 1.04])

        edges = np.linspace(0, 1, 41)
        f2 = go.Figure()
        for flag, name, col in ((0, "Genuine", BLUE), (1, "Fraud", ORANGE)):
            c, _ = np.histogram(test.loc[test["is_fraud"] == flag, "score"], edges)
            f2.add_scatter(x=(edges[1:] + edges[:-1]) / 2, y=np.where(c > 0, c, np.nan), name=name,
                           mode="lines+markers", line=dict(color=col, width=2), marker=dict(size=6),
                           hovertemplate=name + "<br>score %{x:.2f}<br>%{y:,} payments<extra></extra>")
        f2.update_yaxes(type="log", title="Payments (log scale)", dtick=1, tickformat=",")
        f2.update_xaxes(title="Risk score", range=[0, 1])

        imp = pd.DataFrame(info["importance"][:12] or [{"feature": "none", "importance": 0}])[::-1]
        f3 = go.Figure(go.Bar(y=imp["feature"].str.replace("_", " "), x=imp["importance"], orientation="h",
                              marker_color=BLUE, text=[f"{v:.3f}" for v in imp["importance"]],
                              textposition="outside", cliponaxis=False, hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
        f3.update_yaxes(ticksuffix="  ")
        f3.update_xaxes(range=[0, max(imp["importance"].max() * 1.2, .001)], title="Drop in PR-AUC when shuffled")
        cfg = [("Dataset", full.attrs["label"]), ("Split", info["split_text"]),
               ("Training rows", f"{info['train_rows']:,} ({info['train_frauds']:,} frauds)"),
               ("Test rows", f"{info['test_rows']:,} ({info['test_frauds']:,} frauds)"),
               ("Features", f"{info['n_features']} ({len(info['categorical'])} categorical)"),
               ("PR-AUC", f"{info['pr_auc']:.3f}"), ("ROC-AUC", f"{info['roc_auc']:.3f} (flattering at a low fraud rate)"),
               ("Algorithm", "HistGradientBoostingClassifier"),
               ("Settings", ", ".join(f"{k}={v}" for k, v in info["params"].items()))]
        half = int(np.argmax(rec >= .5))
        ninety = int(np.argmax(rec >= .9))
        says = [("target", f"Half of all fraud is found at {prec[half]:.0%} precision",
                 f"That takes only {half + 1:,} alerts, the easy half."),
                ("trend", f"Reaching 90% drops precision to {prec[ninety]:.0%}",
                 f"It takes {ninety + 1:,} alerts. The last cases are the expensive ones to find.")]
        if info["importance"]:
            says.append(("chip", f"Strongest signal: {info['importance'][0]['feature'].replace('_', ' ')}",
                         f"Shuffling it costs the model {info['importance'][0]['importance']:.3f} of PR-AUC."))
        return html.Div([
            insights(*says),
            html.Div([card("Precision-recall curve", "How precision falls as more fraud is caught.", graph(f1, 330, className="draw")),
                      card("Score distribution by class", "Where the two lines overlap, the model cannot decide.", graph(f2, 330, className="draw"))],
                     className="two"),
            html.Div([card("Permutation importance", "What the model relies on. Correlated features share credit.", graph(f3, 380, className="grow-x")),
                      card("Run configuration", "Enough to reproduce this result.", plain_table(["Setting", "Value"], cfg))],
                     className="two")])

    # ------------------------------------------------------------- rules v model
    def findings():
        """Stage 4 and 5 results. They exist only for the synthetic bank, because
        the rules read features that the Kaggle datasets do not have."""
        files = ["recall_by_typology", "app_tradeoff", "queue_ordering", "rule_performance"]
        paths = [OUT / f"{x}.csv" for x in files] + [OUT / "model_metrics.json"]
        if dataset != "synthetic" or not all(p.exists() for p in paths):
            return None
        typ, trade, order, perf = (pd.read_csv(p) for p in paths[:4])
        m = json.loads(paths[4].read_text(encoding="utf-8"))
        rules, mod = m["comparison"]["rules"], m["comparison"]["model_same_alerts"]
        n = f"{rules['alerts']:,.0f}"

        def pair(y, a, b, x_range, fmt, height, **axis):
            """Two horizontal series; (name, values, colour) each."""
            fig = go.Figure()
            for name, vals, col in (b, a):    # drawn bottom-up, so the first ends on top
                fig.add_bar(y=y, x=vals, name=name, orientation="h", marker_color=col,
                            text=[fmt(v) for v in vals], textposition="outside", cliponaxis=False,
                            hovertemplate="%{y}<br>" + name + ": %{text}<extra></extra>")
            fig.update_layout(barmode="group", bargap=.3, legend_traceorder="reversed")
            fig.update_yaxes(ticksuffix="  ", autorange="reversed" if axis.pop("flip", False) else None)
            fig.update_xaxes(range=x_range, **axis)
            return graph(fig, height, className="grow-x")

        share = dict(tickvals=[0, .25, .5, .75, 1], tickformat=".0%")
        whole = lambda v: f"{v:.0%}"
        typ = typ.sort_values("value")
        f1 = pair([nice(i) for i in typ["fraud_type"]], ("Rules", typ["rules_recall"], ORANGE),
                  ("Model", typ["model_recall"], BLUE), [0, 1.15], whole, 340, **share)
        t = trade[trade["alerts"].isin([500, 1000, 1500, 2000])][::-1]
        f2 = pair([f"{a:,} alerts" for a in t["alerts"]], ("APP scams caught", t["app_recall"], PINK),
                  ("Genuine large purchases stopped", t["life_stop_rate"], AMBER), [0, 1.15], whole, 340, **share)
        o = order[order["alerts"].isin([100, 250, 500, 1000])][::-1]
        top = o[["value_by_score", "value_by_expected_loss"]].to_numpy().max()
        f3 = pair([f"{a:,} reviews" for a in o["alerts"]],
                  ("By expected loss", o["value_by_expected_loss"], BLUE),
                  ("By risk score alone", o["value_by_score"], "#9aa5b1"), [0, top * 1.2], money, 340,
                  tickprefix=cur, tickformat="~s")
        p = perf.sort_values("precision")
        f4 = go.Figure(go.Bar(
            y=[r[4:].replace("_", " ").capitalize() for r in p["rule"]], x=p["precision"], orientation="h",
            marker_color=BLUE, text=[whole(v) for v in p["precision"]], textposition="outside", cliponaxis=False,
            customdata=p[["alerts", "reason"]].to_numpy(),
            hovertemplate="%{customdata[1]}<br>%{customdata[0]:,} alerts, %{text} fraud<extra></extra>"))
        f4.update_yaxes(ticksuffix="  ")
        f4.update_xaxes(range=[0, p["precision"].max() * 1.2], tickformat=".0%")
        sep = m["app_vs_life_purchase"]["roc_auc"]
        more = mod["frauds_caught"] - rules["frauds_caught"]
        says = [("shield", f"The model catches {more:,} more frauds for the same work",
                 f"{mod['frauds_caught']:,} against {rules['frauds_caught']:,}, both from {n} alerts.")]
        wins = typ[typ["rules_recall"] > typ["model_recall"]]
        if len(wins):
            w = wins.iloc[-1]
            says.append(("people", f"Keep the rules for {nice(w['fraud_type']).lower()}",
                         f"There the rules catch {w['rules_recall']:.0%} and the model {w['model_recall']:.0%}."))
        o250 = order[order["alerts"] == 250].iloc[0]
        says.append(("list", f"Better queue order stops {o250['value_by_expected_loss'] / o250['value_by_score']:.1f}x the money",
                     f"In 250 reviews: {money(o250['value_by_expected_loss'])} by expected loss, "
                     f"{money(o250['value_by_score'])} by risk score."))
        return html.Div([
            html.Div([
                tile("Rules recall", whole(rules["recall"]), f"{n} alerts", "scale"),
                tile("Model recall", whole(mod["recall"]), "same number of alerts", "chip"),
                tile("Rules precision", whole(rules["precision"]), "share of alerts that are fraud", "scale"),
                tile("Model precision", whole(mod["precision"]), "share of alerts that are fraud", "chip"),
            ], className="tiles"),
            insights(*says),
            html.Div([
                card("Detection rate by typology", f"Rules and model, both at {n} alerts.", f1),
                card("Why APP scams resist detection",
                     f"Catching more scams stops genuine purchases at a similar rate. Asked to tell just these "
                     f"two apart, a model scores AUC {sep:.2f}, where 0.50 is a coin toss.", f2),
                card("Fraud value stopped by queue order", "Ranking by money beats ranking by risk score alone.", f3),
                card("Rule precision", "Share of each rule's flags that are fraud, over all 90 days.", graph(f4, 420, className="grow-x")),
            ], className="two")])

    app = Dash(__name__, title="Fraud console", index_string=PAGE)
    notes = [html.Div(n, className="note") for n in full.attrs["notes"]]
    if info["warning"]:
        notes.insert(0, html.Div(info["warning"], className="warn"))
    app.layout = html.Div([
        html.H1("Fraud console"),
        html.P(f"{full.attrs['label']}. Queue, simulator and model tabs use the {len(test):,} held-out payments.", className="sub"),
        *notes,
        dcc.Tabs(value="overview", children=[
            dcc.Tab(overview(), label="Overview", className="tab ic i-grid", value="overview"),
            *([dcc.Tab(extra, label="Rules v model", className="tab ic i-scale", value="findings")] if (extra := findings()) else []),
            dcc.Tab(queue(), label="Alert queue", className="tab ic i-list", value="queue"),
            dcc.Tab(simulator(), label="Threshold simulator", className="tab ic i-sliders", value="simulator"),
            dcc.Tab(model_tab(), label="Model", className="tab ic i-chip", value="model")])], className="page")

    @app.callback(Output("q-table", "data"), Output("q-count", "children"),
                  Output("q-table", "selected_rows"), Output("q-table", "page_current"),
                  Input("q-dates", "start_date"), Input("q-dates", "end_date"), Input("q-cat", "value"),
                  Input("q-score", "value"), Input("q-amt", "value"))
    def fill_queue(start, end, chosen, min_score, min_amt):
        m = (test["score"] >= (min_score or 0)) & (test["amount"] >= (min_amt or 0))
        if start:
            m &= test["event_time"] >= pd.Timestamp(start)
        if end:                               # the end date is inclusive
            m &= test["event_time"] < pd.Timestamp(end).normalize() + pd.Timedelta(days=1)
        if chosen:
            m &= test["category"].isin(chosen)
        hits = test[m]
        q = hits.nlargest(500, "expected_loss")
        rank = test["score"].rank(ascending=False, method="first").astype(int)
        rows = [{"id": int(i), "transaction_id": r.transaction_id, "time": f"{r.event_time:%d %b %H:%M}",
                 "entity_id": r.entity_id, "category": nice(r.category), "amount": round(float(r.amount), 2),
                 "score": round(float(r.score), 3), "expected_loss": round(float(r.expected_loss), 2),
                 "rank": int(rank[i])} for i, r in zip(q.index, q.itertuples())]
        text = f"{len(hits):,} payments match, {money(hits['expected_loss'].sum())} expected loss."
        if len(hits) > len(q):
            text += f" Showing the top {len(q)}."
        return rows, text, [], 0

    # Clicking anywhere on a row opens the case, not only its selector button.
    @app.callback(Output("case", "children"), Input("q-table", "selected_row_ids"),
                  Input("q-table", "active_cell"), Input("q-table", "data"))
    def open_case(selected, cell, _data):
        # New filters: close the open case rather than show one no longer listed.
        if any(t["prop_id"] == "q-table.data" for t in dash.callback_context.triggered):
            return None
        i = None
        if dash.callback_context.triggered_prop_ids.get("q-table.active_cell") and cell:
            i = cell.get("row_id")
        elif selected:
            i = selected[0]
        return case_detail(int(i)) if i is not None else dash.no_update

    N = len(ys)
    type_order = pd.Series(amts[ys == 1]).groupby(grp[ys == 1]).sum().sort_values().index
    glide = dict(duration=350, easing="cubic-in-out")
    grid = np.unique(np.round(np.linspace(.0005, .10, 200) * N).astype(int).clip(1))

    @app.callback(Output("s-tiles", "children"), Output("s-insight", "children"), Output("s-curve", "figure"),
                  Output("s-outcome", "figure"), Output("s-type", "figure"), Input("s-pct", "value"))
    def simulate(p):
        n = max(1, int(round(p / 100 * N)))
        o = model.at_volume(ys, amts, n)
        hours = n / CASES_PER_HOUR
        tiles = [tile("Alerts raised", f"{n:,}", f"{p:g}% of {N:,} payments", "alert"),
                 tile("Review hours", f"{hours:,.0f}", f"at {CASES_PER_HOUR} cases an hour", "clock"),
                 tile("Precision", f"{o['precision']:.0%}", f"{o['caught']:,} of {n:,} alerts are fraud", "target"),
                 tile("Recall", share_text(o["recall"]), f"{o['caught']:,} of {o['caught'] + o['missed']:,} frauds", "search"),
                 tile("False positives", f"{o['false_pos']:,}", "genuine payments stopped", "people"),
                 tile("Frauds missed", f"{o['missed']:,}", "not in the queue", "missed", "bad"),
                 tile("Value stopped", money(o["stopped"]), "fraud value in the queue", "caught", "good"), tile("Value still lost", money(o["lost"]), "fraud value not reviewed", "money", "bad"),
                 tile("Score cut-off", f"{ss[n - 1]:.3f}", "lowest score reviewed", "sliders")]
        x = grid / N
        f1 = go.Figure()
        for vals, name, col, at in ((cum[grid - 1] / grid, "Precision", GREEN, o["precision"]),
                                    (cum[grid - 1] / max(cum[-1], 1), "Recall", BLUE, o["recall"])):
            f1.add_scatter(x=x, y=vals, mode="lines", name=name, line=dict(color=col, width=2),
                           hovertemplate=name + " %{y:.0%} at %{x:.2%} reviewed<extra></extra>")
            f1.add_scatter(x=[n / N], y=[at], mode="markers", showlegend=False, hoverinfo="skip",
                           marker=dict(size=11, color=col, line=dict(color="white", width=2)))
        f1.add_vline(x=n / N, line=dict(color=MUTED, width=1.5, dash="dash"))
        f1.update_xaxes(title="Share of payments reviewed", tickformat=".0%", range=[0, .102])
        f1.update_yaxes(tickformat=".0%", range=[0, 1.05])
        f1.update_layout(height=310)

        labels = ["Frauds missed", "False positives", "Frauds caught"]
        vals = [o["missed"], o["false_pos"], o["caught"]]
        f2 = go.Figure(go.Bar(y=labels, x=vals, orientation="h", marker_color=[RED, AMBER, GREEN],
                              text=[f"{v:,}" for v in vals], textposition="outside", cliponaxis=False,
                              hovertemplate="%{y}: %{x:,}<extra></extra>"))
        f2.update_yaxes(ticksuffix="  ")
        f2.update_xaxes(range=[0, max(vals) * 1.2 or 1], tickformat=",")
        f2.update_layout(height=310, transition=glide)

        fr = ys == 1
        t = pd.DataFrame({"g": grp[fr], "hit": np.arange(N)[fr] < n}).groupby("g")["hit"].agg(["mean", "size", "sum"])
        # Fixed order, so a moving slider changes bar lengths and never shuffles rows.
        t = t.reindex(type_order)
        st = [status(v) for v in t["mean"]]
        f3 = go.Figure(go.Bar(y=[nice(i) for i in t.index], x=t["mean"], orientation="h",
                              marker_color=[c for c, _ in st], textposition="outside", cliponaxis=False,
                              text=[f"{share_text(v)} {w}" for v, (_, w) in zip(t["mean"], st)],
                              customdata=t[["sum", "size"]].to_numpy(),
                              hovertemplate="%{y}<br>%{customdata[0]:,} of %{customdata[1]:,} caught<extra></extra>"))
        f3.update_yaxes(ticksuffix="  ")
        f3.update_xaxes(range=[0, 1.15], tickvals=[0, .25, .5, .75, 1], tickformat=".0%")
        f3.update_layout(height=70 + 42 * len(t), transition=glide)

        step = min(100, N - n)
        extra = int(cum[n + step - 1] - cum[n - 1])
        weak = t["mean"].idxmin()
        says = insights(
            ("trend", f"The next {step} reviews would find {extra} more fraud{'' if extra == 1 else 's'}",
             "Compare that with the cost of the extra hours before widening the queue."),
            ("alert", f"Weakest spot: {nice(weak)}, {share_text(t['mean'][weak])} caught",
             f"{int(t['size'][weak] - t['sum'][weak]):,} of {int(t['size'][weak]):,} cases missed."),
            ("clock", f"{money(o['stopped'] / hours)} of fraud stopped per review hour",
             f"An average over all {hours:,.0f} hours, at {CASES_PER_HOUR} cases an hour."))
        return tiles, says, f1, f2, f3

    # The sweep runs in the browser: the server only answers each new slider value.
    app.clientside_callback(
        """function (clicks, ticks, value, stopped) {
            const no = window.dash_clientside.no_update;
            const pressed = window.dash_clientside.callback_context.triggered.some(t => t.prop_id === "s-play.n_clicks");
            const idle = [true, "Play from 0.5% to 10%", "play ic i-play"], busy = [false, "Pause", "play ic i-pause"];
            if (pressed) return stopped ? [value >= 10 || value === 2 ? 0.5 : no, ...busy] : [no, ...idle];
            if (stopped) return [no, no, no, no];
            const next = Math.min(10, Math.floor(value * 2 + 1) / 2);
            return next >= 10 ? [10, ...idle] : [next, ...busy];
        }""",
        Output("s-pct", "value"), Output("s-tick", "disabled"), Output("s-play", "children"), Output("s-play", "className"),
        Input("s-play", "n_clicks"), Input("s-tick", "n_intervals"), State("s-pct", "value"), State("s-tick", "disabled"),
        prevent_initial_call=True)

    return app


def parse_args():
    p = argparse.ArgumentParser(description="Interactive fraud console")
    p.add_argument("--dataset", default="synthetic", choices=list(adapters.ADAPTERS))
    p.add_argument("--port", type=int, default=8050)
    # Local only by default; exposing case data on the network should be a choice.
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--no-cache", action="store_true", help="retrain instead of using saved scores")
    p.add_argument("--debug", action="store_true")
    return p.parse_args()


def start(dataset, use_cache):
    try:
        return create_app(dataset, use_cache)
    except adapters.DatasetMissing as e:
        sys.exit(str(e))


if __name__ == "__main__":
    args = parse_args()
    app = start(args.dataset, not args.no_cache)
    server = app.server
    app.run(host=args.host, port=args.port, debug=args.debug)
else:
    app = start(os.environ.get("FRAUD_DATASET", "synthetic"), True)
    server = app.server
