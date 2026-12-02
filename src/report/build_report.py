"""Build the visual reports: one self-contained HTML page per exchange + index.

Each page contains, in this order:

1. a colour-coded ranking table of the tickers (mentions / sentiment / direction);
2. a sentiment heatmap over time;
3. mentions per source;
4. price charts with support/resistance lines and a sentiment overlay;
5. predicted vs actual price at n+1;
6. the model comparison table (every model against the naive baseline);
7. news headlines per ticker;
8. methodology and limitations.

The HTML embeds Plotly inline, so it opens by double-click with no internet.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from html import escape
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.config import DATA_PROCESSED, REPORTS_DIR, Config, Exchange
from src.logutil import get_logger
from src.report.cards import build_cards

log = get_logger("report")

COLORS = {
    "bullish": "#16a34a",
    "bearish": "#dc2626",
    "neutral": "#6b7280",
    "accent": "#2563eb",
    "ink": "#0f172a",
    "muted": "#64748b",
    "grid": "#e2e8f0",
}

CSS = """
:root { color-scheme: light; }
* { box-sizing: border-box; }
body { margin:0; background:#f8fafc; color:#0f172a;
       font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
.wrap { max-width: 1240px; margin: 0 auto; padding: 32px 24px 80px; }
header { border-bottom: 3px solid #2563eb; padding-bottom: 18px; margin-bottom: 28px; }
h1 { font-size: 30px; margin: 0 0 6px; letter-spacing:-0.02em; }
h2 { font-size: 20px; margin: 38px 0 6px; }
h3 { font-size: 15px; margin: 0 0 4px; }
p, li { line-height: 1.6; color:#334155; }
.sub { color:#64748b; font-size: 14px; }
.meta { display:flex; flex-wrap:wrap; gap:10px; margin-top:14px; }
.chip { background:#eef2ff; color:#3730a3; border-radius:999px; padding:4px 12px; font-size:12px; font-weight:600; }
.card { background:#fff; border:1px solid #e2e8f0; border-radius:12px; padding:18px 20px; margin:14px 0; }
.grid2 { display:grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap:16px; }
table { width:100%; border-collapse: collapse; font-size: 13px; background:#fff; }
th { text-align:left; padding:10px 8px; border-bottom:2px solid #e2e8f0; color:#475569;
     font-size:11px; text-transform:uppercase; letter-spacing:0.04em; }
td { padding:9px 8px; border-bottom:1px solid #f1f5f9; vertical-align: top; }
tr:hover td { background:#f8fafc; }
.pill { display:inline-block; padding:2px 9px; border-radius:999px; font-size:11px; font-weight:700; }
.bullish { background:#dcfce7; color:#15803d; }
.bearish { background:#fee2e2; color:#b91c1c; }
.neutral { background:#f1f5f9; color:#475569; }
.num { text-align:right; font-variant-numeric: tabular-nums; }
.up { color:#15803d; font-weight:600; }
.down { color:#b91c1c; font-weight:600; }
.note { font-size:12px; color:#64748b; }
.warn { background:#fffbeb; border:1px solid #fde68a; border-radius:10px; padding:14px 16px; }
footer { margin-top:48px; border-top:1px solid #e2e8f0; padding-top:16px; font-size:12px; color:#94a3b8; }
a { color:#2563eb; text-decoration:none; }
a:hover { text-decoration:underline; }
"""


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def _load_optional_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _fmt_pct(value) -> str:
    if value is None or pd.isna(value):
        return "–"
    cls = "up" if float(value) > 0 else ("down" if float(value) < 0 else "")
    return f'<span class="{cls}">{float(value):+.2f}%</span>'


def _fig_html(fig: go.Figure, first: bool = False) -> str:
    """Render a figure to a div, embedding plotly.js only on the first one."""
    fig.update_layout(
        template="plotly_white",
        margin=dict(l=50, r=50, t=50, b=40),
        font=dict(family="-apple-system, Segoe UI, Roboto, sans-serif", size=12,
                  color=COLORS["ink"]),
        paper_bgcolor="white",
        plot_bgcolor="white",
    )
    return fig.to_html(full_html=False, include_plotlyjs="inline" if first else False,
                       config={"displayModeBar": False})


# ---------------------------------------------------------------------------
# Individual sections
# ---------------------------------------------------------------------------
def ranking_table(cards: list[dict]) -> str:
    """Colour-coded table sorted by mentions, then by sentiment."""
    ordered = sorted(cards, key=lambda c: (-c["mentions"], -c["sentiment"]))
    rows = []
    for c in ordered:
        direction = c["direction"]
        src = " · ".join(f"{k}:{v}" for k, v in sorted(c["mentions_by_source"].items())) or "–"
        support = ", ".join(f"{v:,.2f}" for v in c.get("support") or []) or "–"
        resist = ", ".join(f"{v:,.2f}" for v in c.get("resistance") or []) or "–"
        rows.append(f"""
        <tr>
          <td><b>{escape(c['code'])}</b><br><span class="note">{escape(c['name'])}</span></td>
          <td class="num">{c['current_price'] if c['current_price'] is not None else '–'}</td>
          <td class="num">{_fmt_pct(c['change_24h'])}</td>
          <td class="num">{_fmt_pct(c['change_10d'])}</td>
          <td class="num">{c['mentions']}<br><span class="note">{escape(src)}</span></td>
          <td class="num">{c['sentiment']:+.3f}<br><span class="note">news {c['news_sentiment']:+.2f}</span></td>
          <td><span class="pill {direction}">{direction}</span></td>
          <td class="num">{c['confidence']}%</td>
          <td>{escape(c['position'])}<br><span class="note">L{c['position_counts']['long']} / S{c['position_counts']['short']}</span></td>
          <td class="num"><span class="note">S</span> {escape(support)}<br><span class="note">R</span> {escape(resist)}</td>
        </tr>""")
    return f"""
    <table>
      <thead><tr>
        <th>Ticker</th><th class="num">Price</th><th class="num">24h</th><th class="num">10d</th>
        <th class="num">Mentions<br>(by source)</th><th class="num">Sentiment</th><th>Direction</th>
        <th class="num">Confidence</th><th>Position</th><th class="num">Support / Resistance</th>
      </tr></thead>
      <tbody>{''.join(rows)}</tbody>
    </table>"""


def sentiment_heatmap(sent_bars: pd.DataFrame, tickers: list[str], first: bool = True) -> str:
    """Mean weighted sentiment per ticker per calendar day (UTC)."""
    if sent_bars.empty:
        return "<p class='note'>No sentiment data to plot.</p>"
    df = sent_bars.copy()
    df["day"] = pd.to_datetime(df["bar_start_utc"], utc=True).dt.strftime("%m-%d")
    pivot = df.pivot_table(index="ticker", columns="day", values="weighted_sentiment",
                           aggfunc="mean").reindex(tickers)
    fig = go.Figure(go.Heatmap(
        z=pivot.values,
        x=list(pivot.columns),
        y=[t.split(".")[0] for t in pivot.index],
        colorscale=[[0, "#dc2626"], [0.5, "#f8fafc"], [1, "#16a34a"]],
        zmid=0, zmin=-0.8, zmax=0.8,
        colorbar=dict(title="sentiment", thickness=12),
        hovertemplate="%{y} on %{x}<br>sentiment %{z:.3f}<extra></extra>",
    ))
    fig.update_layout(title="Sentiment by day (engagement-weighted, blank = no posts)",
                      height=110 + 42 * len(pivot.index))
    # This is the first chart on the page, so it embeds plotly.js: the report then
    # works when opened by double-click, with no internet and no local server.
    return _fig_html(fig, first=first)


def mentions_chart(sent_bars: pd.DataFrame, tickers: list[str]) -> str:
    """Mentions per source, stacked, per ticker."""
    if sent_bars.empty:
        return "<p class='note'>No mention data to plot.</p>"
    df = sent_bars.copy()
    source_cols = [c for c in df.columns if c.startswith("mentions_")]
    grouped = df.groupby("ticker")[source_cols].sum().reindex(tickers).fillna(0)
    fig = go.Figure()
    palette = {"mentions_lihkg": "#2563eb", "mentions_naver": "#7c3aed",
               "mentions_telegram": "#0891b2"}
    for col in source_cols:
        fig.add_bar(name=col.replace("mentions_", ""), x=[t.split(".")[0] for t in grouped.index],
                    y=grouped[col], marker_color=palette.get(col, COLORS["accent"]))
    fig.update_layout(barmode="stack", title="Mentions per source",
                      yaxis_title="posts", height=380, legend_title="source")
    return _fig_html(fig)


def price_with_levels(bars_h: pd.DataFrame, sent_bars: pd.DataFrame, card: dict) -> str:
    """Price line + support/resistance lines + per-bar sentiment overlay."""
    ticker = card["ticker"]
    b = bars_h[bars_h["ticker"] == ticker].sort_values("bar_start_utc")
    if b.empty:
        return f"<p class='note'>No price data for {escape(ticker)}.</p>"
    s = sent_bars[sent_bars["ticker"] == ticker] if not sent_bars.empty else pd.DataFrame()

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(
        x=b["bar_start_utc"], y=b["close"], name="close",
        line=dict(color=COLORS["ink"], width=2),
        hovertemplate="%{x|%m-%d %H:%M}<br>close %{y:,.2f}<extra></extra>",
    ), secondary_y=False)

    # Lines only, no on-chart labels: two nearby levels overlap their text and the
    # right-hand sentiment axis leaves no clean space. The nearest levels are in
    # the title, and every level is listed in the ranking table.
    for level in card.get("resistance") or []:
        fig.add_hline(y=level, line=dict(color=COLORS["bearish"], width=1, dash="dash"),
                      secondary_y=False)
    for level in card.get("support") or []:
        fig.add_hline(y=level, line=dict(color=COLORS["bullish"], width=1, dash="dash"),
                      secondary_y=False)

    if not s.empty:
        # A line reads much better than bars when values hover near zero.
        fig.add_trace(go.Scatter(
            x=s["bar_start_utc"], y=s["weighted_sentiment"], name="sentiment",
            mode="lines+markers",
            line=dict(color=COLORS["accent"], width=1.5),
            marker=dict(size=5, color=COLORS["accent"]),
            opacity=0.75, hovertemplate="sentiment %{y:.3f}<extra></extra>",
        ), secondary_y=True)

    fig.update_yaxes(title_text=f"price ({card['currency']})", secondary_y=False)
    # Sentiment rarely reaches +/-1 over a 10-day window; a tight range keeps the
    # overlay readable instead of squashing it against the zero line.
    lo = min(-0.25, float(s["weighted_sentiment"].min()) - 0.1) if not s.empty else -1
    hi = max(0.25, float(s["weighted_sentiment"].max()) + 0.1) if not s.empty else 1
    fig.update_yaxes(title_text="sentiment", range=[lo, hi], secondary_y=True,
                     showgrid=False)
    support_txt = f"{card['support'][0]:,.2f}" if card.get("support") else "–"
    resistance_txt = f"{card['resistance'][0]:,.2f}" if card.get("resistance") else "–"
    fig.update_layout(
        title=(f"{escape(card['code'])} {escape(card['name'])} — nearest support "
               f"{support_txt} (green) · resistance {resistance_txt} (red) · sentiment (blue)"),
        height=330, showlegend=False, margin=dict(l=60, r=70, t=50, b=40),
    )
    return _fig_html(fig)


def prediction_chart(predictions: pd.DataFrame, card: dict) -> str:
    """Out-of-sample predicted vs actual price at n+1 for one ticker."""
    ticker = card["ticker"]
    if predictions.empty:
        return "<p class='note'>No out-of-sample predictions.</p>"
    p = predictions[(predictions["ticker"] == ticker) &
                    (predictions["model"] == "ridge") &
                    (predictions["sentiment"] == "with")].sort_values("bar_start_utc")
    if p.empty:
        return "<p class='note'>No out-of-sample predictions for this model.</p>"
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=p["bar_start_utc"], y=p["next_close"], name="actual n+1",
                             line=dict(color=COLORS["ink"], width=2)))
    fig.add_trace(go.Scatter(x=p["bar_start_utc"], y=p["pred_close"], name="predicted n+1",
                             line=dict(color=COLORS["accent"], width=2, dash="dot")))
    fig.add_trace(go.Scatter(x=p["bar_start_utc"], y=p["close"], name="close at n",
                             line=dict(color=COLORS["muted"], width=1, dash="dash")))
    fig.update_layout(title=f"{escape(card['code'])} — predicted vs actual next-bar close",
                      height=300, legend=dict(orientation="h", y=-0.2))
    return _fig_html(fig)


def metrics_table(metrics: pd.DataFrame, predictions: pd.DataFrame) -> str:
    """Model comparison against the naive baseline."""
    if metrics.empty:
        return "<p class='note'>No model metrics available.</p>"

    naive_rmse = metrics.loc[metrics["model"] == "naive", "rmse"]
    naive = float(naive_rmse.iloc[0]) if len(naive_rmse) else None
    rows = []
    for _, r in metrics.sort_values(["model", "sentiment_features"]).iterrows():
        delta = ""
        if naive and r["model"] != "naive":
            pct = (r["rmse"] / naive - 1) * 100
            cls = "up" if pct < 0 else "down"
            delta = f'<span class="{cls}">{pct:+.1f}%</span>'
        rows.append(f"""
        <tr>
          <td><b>{escape(str(r['model']))}</b></td>
          <td>{escape(str(r['sentiment_features']))}</td>
          <td class="num">{r['rmse']:,.3f}</td>
          <td class="num">{r['mae']:,.3f}</td>
          <td class="num">{r['mape']:.3f}%</td>
          <td class="num">{r['dir_acc']:.1f}%</td>
          <td class="num">{r['n_preds']}</td>
          <td class="num">{delta or '—'}</td>
        </tr>""")
    return f"""
    <table>
      <thead><tr><th>Model</th><th>Sentiment features</th><th class="num">RMSE</th>
        <th class="num">MAE</th><th class="num">MAPE</th><th class="num">Directional acc.</th>
        <th class="num">n</th><th class="num">RMSE vs naive</th></tr></thead>
      <tbody>{''.join(rows)}</tbody>
    </table>"""


def per_ticker_metrics_table(per_ticker: pd.DataFrame, tickers: list[str]) -> str:
    """RMSE% and directional accuracy per ticker, ridge-with-sentiment vs naive."""
    if per_ticker.empty:
        return "<p class='note'>No per-ticker metrics available.</p>"
    df = per_ticker[per_ticker["ticker"].isin(tickers)]
    rows = []
    for ticker in tickers:
        g = df[df["ticker"] == ticker]
        if g.empty:
            continue

        def cell(model: str, sentiment: str, column: str) -> str:
            hit = g[(g["model"] == model) & (g["sentiment_features"] == sentiment)]
            if hit.empty:
                return "–"
            value = hit.iloc[0][column]
            if pd.isna(value):
                return "n/a"
            return f"{value:.2f}" if column == "rmse_pct" else f"{value:.1f}%"

        naive_rmse = g[(g["model"] == "naive")]["rmse_pct"]
        ridge_rmse = g[(g["model"] == "ridge") & (g["sentiment_features"] == "with")]["rmse_pct"]
        verdict = "–"
        if len(naive_rmse) and len(ridge_rmse):
            better = float(ridge_rmse.iloc[0]) < float(naive_rmse.iloc[0])
            verdict = (f"<span class='up'>sentiment model better</span>" if better
                       else f"<span class='down'>naive better</span>")
        rows.append(f"""<tr><td><b>{escape(ticker.split('.')[0])}</b></td>
          <td class='num'>{cell('naive','n/a','rmse_pct')}</td>
          <td class='num'>{cell('ridge','with','rmse_pct')}</td>
          <td class='num'>{cell('ridge','without','rmse_pct')}</td>
          <td class='num'>{cell('ridge','with','dir_acc')}</td>
          <td>{verdict}</td></tr>""")
    return f"""<table><thead><tr><th>Ticker</th>
      <th class='num'>Naive RMSE%</th><th class='num'>Ridge + sentiment RMSE%</th>
      <th class='num'>Ridge, no sentiment RMSE%</th><th class='num'>Ridge dir. acc.</th>
      <th>Verdict</th></tr></thead><tbody>{''.join(rows)}</tbody></table>"""


def news_section(cards: list[dict], news: pd.DataFrame) -> str:
    blocks = []
    for c in sorted(cards, key=lambda x: -x["mentions"]):
        tn = news[news["ticker"] == c["ticker"]].copy()
        if tn.empty:
            continue
        tn["published_at"] = pd.to_datetime(tn["published_at"], utc=True, errors="coerce")
        tn = tn.sort_values("published_at", ascending=False).head(3)
        items = []
        for _, row in tn.iterrows():
            summary = (row.get("summary") or row.get("snippet") or "")[:220]
            published = row["published_at"].strftime("%d %b %H:%M") if pd.notna(row["published_at"]) else "–"
            items.append(
                f"<li><a href='{escape(str(row['url']))}' target='_blank'>{escape(str(row['title']))}</a>"
                f"<br><span class='note'>{escape(str(row.get('source') or ''))} · {published}</span>"
                f"<br>{escape(summary)}</li>")
        blocks.append(f"<div class='card'><h3>{escape(c['code'])} · {escape(c['name'])}</h3>"
                      f"<ul>{''.join(items)}</ul></div>")
    return "<div class='grid2'>" + "".join(blocks) + "</div>" if blocks else \
        "<p class='note'>No news stored.</p>"


# ---------------------------------------------------------------------------
# Page assembly
# ---------------------------------------------------------------------------
def build_exchange_report(exchange: Exchange, cards: list[dict], posts: pd.DataFrame,
                          sent_bars: pd.DataFrame, news: pd.DataFrame,
                          bars_h: pd.DataFrame, predictions: pd.DataFrame,
                          metrics: pd.DataFrame, sources: list[str],
                          per_ticker: pd.DataFrame | None = None) -> Path:
    tickers = [t.ticker for t in exchange.tickers]
    ex_cards = [c for c in cards if c["exchange"] == exchange.id]
    ex_sent = sent_bars[sent_bars["ticker"].isin(tickers)]
    ex_bars = bars_h[bars_h["ticker"].isin(tickers)]
    ex_posts = posts[posts["ticker"].isin(tickers)]
    ex_news = news[news["ticker"].isin(tickers)]

    date_min = pd.to_datetime(ex_posts["timestamp_utc"], utc=True).min()
    date_max = pd.to_datetime(ex_posts["timestamp_utc"], utc=True).max()
    date_range = (f"{date_min:%d %b %Y} – {date_max:%d %b %Y}"
                  if pd.notna(date_min) else "no post data")

    figs: list[str] = []
    figs.append(sentiment_heatmap(ex_sent, tickers))
    figs.append(mentions_chart(ex_sent, tickers))
    price_figs = "".join(f"<div class='card'>{price_with_levels(ex_bars, ex_sent, c)}</div>"
                         for c in sorted(ex_cards, key=lambda x: -x["mentions"]))
    pred_figs = "".join(f"<div class='card'>{prediction_chart(predictions, c)}</div>"
                        for c in sorted(ex_cards, key=lambda x: -x["mentions"]))

    # Per-ticker source coverage: a configured source that returned no posts is
    # stated on the page, not hidden behind an exchange-level total.
    missing_pairs = [
        (t, s) for t in tickers for s in sources
        if ex_posts[(ex_posts["ticker"] == t) & (ex_posts["source"] == s)].empty
    ]
    fully_covered = sum(
        1 for t in tickers
        if all(not ex_posts[(ex_posts["ticker"] == t) & (ex_posts["source"] == s)].empty
               for s in sources)
    )
    coverage_note = (
        f"{fully_covered} of {len(tickers)} tickers have posts from every configured "
        f"source; {len(missing_pairs)} of {len(tickers) * len(sources)} "
        f"(ticker, source) pairs returned zero posts"
        + (" (" + ", ".join(f"{t}: no {s}" for t, s in missing_pairs) + ")" if missing_pairs else "")
        + ". Tickers without both sources are effectively a single-source signal."
    )

    generated = datetime.now(timezone.utc).strftime("%d %b %Y %H:%M UTC")
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>{escape(exchange.name)} — sentiment &amp; n+1 price report</title>
<style>{CSS}</style></head>
<body><div class="wrap">
<header>
  <h1>{escape(exchange.name)} — retail sentiment &amp; n+1 price prediction</h1>
  <div class="sub">CrowdWisdomTrading internship assessment · generated {generated}</div>
  <div class="meta">
    <span class="chip">window: {date_range}</span>
    <span class="chip">bar size: hourly</span>
    <span class="chip">social sources: {escape(" + ".join(sources))}</span>
    <span class="chip">news: Exa</span>
    <span class="chip">prices: yfinance</span>
    <span class="chip">posts: {len(ex_posts)}</span>
  </div>
</header>

<h2>1 · Ranking by social mentions, sentiment and direction</h2>
<p class="note">Sorted by number of mentions. Sentiment is engagement-weighted and in [-1, +1].
Confidence blends mention volume, agreement between posts and agreement between sources.</p>
<div class="card">{ranking_table(ex_cards)}</div>

<h2>2 · Sentiment over time</h2>
<div class="card">{figs[0]}</div>
<div class="card">{figs[1]}</div>

<h2>3 · Price, support/resistance and sentiment</h2>
<p class="note">Dashed green lines are the two nearest supports, dashed red the two nearest
resistances (swing highs/lows + floor-trader pivots + 20-bar / 10-day range).</p>
{price_figs}

<h2>4 · Predicted vs actual price at n+1 (out-of-sample)</h2>
<p class="note">n+1 = the next hourly bar. Points come only from walk-forward test folds,
so the model never saw them during training. Model shown: ridge regression with sentiment features.</p>
{pred_figs}

<h2>5 · Model comparison (walk-forward, out-of-sample)</h2>
<div class="card">{metrics_table(metrics, predictions)}</div>
<p class="note">Pooled metrics mix a KRW 195,000 stock with a HKD 130 stock, so RMSE in
price units is dominated by the most expensive ticker. RMSE% (error as a share of price)
is the comparable number; the per-ticker table below is the honest view.</p>
<div class="card">{per_ticker_metrics_table(per_ticker if per_ticker is not None else pd.DataFrame(), tickers)}</div>

<h2>6 · News headlines</h2>
{news_section(ex_cards, ex_news)}

<h2>7 · Methodology and limitations</h2>
<div class="card">
  <p><b>Pipeline.</b> Apify actors scrape public posts from {escape(", ".join(sources))};
  every timestamp is converted to UTC and each post is assigned to the hourly bar in which it
  was written (or the next bar if the market was closed). A feature for bar <i>t</i> may only
  use information that existed before bar <i>t</i> closed — enforced by an assertion in the
  pipeline and by unit tests.</p>
  <p><b>Sentiment.</b> Multilingual finance lexicon with negation and intensifier handling
  (optional local transformer / LLM backends are configurable), weighted by log-scaled likes,
  replies, views and author followers, capped so one viral post cannot dominate.</p>
  <p><b>Prediction.</b> Target = next hourly return. Models: naive (price at n+1 = price at n),
  ridge regression and gradient boosting, each with and without sentiment features, evaluated
  with an expanding-window walk-forward split. Metrics: RMSE, MAE, MAPE on price and directional
  accuracy, always compared with the naive baseline.</p>
  <p><b>Source coverage.</b> {escape(coverage_note)}</p>
  <p class="warn"><b>Limitations.</b> The window is only 10 days (~60 hourly bars per ticker),
  so the out-of-sample sample is tiny and the confidence intervals around every metric are wide.
  Telegram posts are channel/news content rather than pure retail chatter, LIHKG exposes no view
  or follower counts, and Naver exposes no follower counts. Missing fields are stored as null and
  never imputed with invented values. A negative result here means "not enough data to detect an
  edge", not "sentiment does not work".</p>
</div>

<footer>Data: Apify ({escape(", ".join(sources))}), Exa news, Yahoo Finance via yfinance.
Generated by the CWT sentiment pipeline. Not investment advice.</footer>
</div></body></html>"""

    path = REPORTS_DIR / f"{exchange.id.lower()}_report.html"
    path.write_text(html, encoding="utf-8")
    log.info("wrote %s (%.1f KB)", path, path.stat().st_size / 1024)
    return path


def build_index(exchange_paths: list[Path], cards: list[dict], cfg: Config) -> Path:
    generated = datetime.now(timezone.utc).strftime("%d %b %Y %H:%M UTC")
    links = "".join(
        f"<div class='card'><h2 style='margin-top:0'>{escape(ex.name)}</h2>"
        f"<p class='note'>{len([c for c in cards if c['exchange'] == ex.id])} tickers · "
        f"sources: {escape(', '.join(ex.sources))}</p>"
        f"<p><a href='{p.name}'>Open the {escape(ex.city)} report →</a></p></div>"
        for ex, p in zip(cfg.exchanges, exchange_paths))

    summary_rows = "".join(
        f"<tr><td>{escape(c['exchange'])}</td><td><b>{escape(c['code'])}</b></td>"
        f"<td>{escape(c['name'])}</td><td class='num'>{c['current_price']}</td>"
        f"<td class='num'>{c['sentiment']:+.3f}</td>"
        f"<td><span class='pill {c['direction']}'>{c['direction']}</span></td>"
        f"<td class='num'>{c['mentions']}</td><td class='num'>{c['confidence']}%</td>"
        f"<td>{escape(c['divergence'])}</td></tr>"
        for c in sorted(cards, key=lambda x: (x["exchange"], -x["mentions"])))

    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>Sentiment → n+1 price · report index</title><style>{CSS}</style></head>
<body><div class="wrap">
<header><h1>Retail sentiment → n+1 price prediction</h1>
<div class="sub">Hong Kong (HKEX) and South Korea (KRX) · generated {generated}</div>
<div class="meta"><span class="chip">2 sources per exchange</span>
<span class="chip">Apify + Exa + yfinance</span>
<span class="chip">walk-forward validation</span></div></header>
{links}
<h2>All tickers</h2>
<div class="card"><table><thead><tr><th>Exchange</th><th>Ticker</th><th>Name</th>
<th class="num">Price</th><th class="num">Sentiment</th><th>Direction</th>
<th class="num">Mentions</th><th class="num">Confidence</th><th>Divergence</th>
</tr></thead><tbody>{summary_rows}</tbody></table></div>
<footer>Not investment advice. See each exchange page for methodology and limitations.</footer>
</div></body></html>"""
    path = REPORTS_DIR / "index.html"
    path.write_text(html, encoding="utf-8")
    log.info("wrote %s", path)
    return path


def build_all_reports(cfg: Config) -> list[Path]:
    """Generate the signal cards, both exchange reports and the index page."""
    cards = build_cards(cfg)

    def load(name: str) -> pd.DataFrame:
        p = DATA_PROCESSED / name
        if not p.exists():
            log.warning("missing artefact: %s", p)
            return pd.DataFrame()
        return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)

    posts = load("posts_scored.parquet")
    sent_bars = load("sentiment_bars.parquet")
    news = load("news_scored.parquet")
    bars_h = load("bars_hourly.parquet")
    predictions = load("predictions.csv")
    metrics = load("model_metrics.csv")
    per_ticker = load("model_metrics_by_ticker.csv")

    paths: list[Path] = []
    for exchange in cfg.exchanges:
        paths.append(build_exchange_report(
            exchange, cards, posts, sent_bars, news, bars_h, predictions, metrics,
            exchange.sources, per_ticker))

    paths.append(build_index(paths, cards, cfg))

    # Also export the cards as CSV/JSON for reviewers who prefer raw numbers.
    pd.DataFrame(cards).to_csv(DATA_PROCESSED / "signal_cards.csv", index=False)
    return paths
