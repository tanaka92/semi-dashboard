"""
半導体ダッシュボード（GitHub Actions で自動更新）

  python semi_dashboard.py --daily   業績データ・予想PERを取得して data/fundamentals.json に保存（1日1回）
  python semi_dashboard.py --build   株価を取得してページ site/index.html を作る（15分ごと）

銘柄は tickers.csv、手入力データは data/ の CSV を編集する。
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import yfinance as yf
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.spatial.distance import squareform

BASE = Path(__file__).resolve().parent
TICKERS_CSV = BASE / "tickers.csv"
INDUSTRY_CSV = BASE / "data" / "industry_monthly.csv"
CAPEX_CSV = BASE / "data" / "customer_capex.csv"
FUND_JSON = BASE / "data" / "fundamentals.json"
SITE_DIR = BASE / "site"

BENCHMARK = "^SOX"
JST = ZoneInfo("Asia/Tokyo")
PRICE_PERIOD = "2y"
CORR_WEEKS = 104          # 相関を測る期間（週）
CLUSTER_DISTANCE = 0.5    # 小さいほど細かく分かれる（1 - 相関 の平均がこれ以下なら同じグループ）


# ---------------------------------------------------------------------------
# 共通
# ---------------------------------------------------------------------------
def load_tickers() -> pd.DataFrame:
    return pd.read_csv(TICKERS_CSV, comment="#", dtype=str).dropna(subset=["ticker"])


def _retry(fn, label: str, tries: int = 3, wait: float = 5.0):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # 取得制限などは少し待ってやり直す
            print(f"  {label}: 失敗 {i + 1}/{tries} ({type(e).__name__}: {e})")
            time.sleep(wait * (i + 1))
    return None


# ---------------------------------------------------------------------------
# 1日1回：業績データ
# ---------------------------------------------------------------------------
REVENUE_ROWS = ["Total Revenue", "TotalRevenue", "Operating Revenue", "OperatingRevenue"]
GROSS_ROWS = ["Gross Profit", "GrossProfit"]


def _pick(q: pd.DataFrame, names: list[str]):
    for n in names:
        if n in q.index:
            return q.loc[n]
    return None


def fetch_fundamentals_one(sym: str) -> dict:
    t = yf.Ticker(sym)
    out: dict = {}
    info = _retry(lambda: t.info, f"{sym} info") or {}
    if info.get("forwardPE"):
        out["forward_pe"] = round(float(info["forwardPE"]), 1)

    q = _retry(lambda: t.quarterly_income_stmt, f"{sym} 四半期決算")
    if q is None or q.empty:
        q = _retry(lambda: t.get_income_stmt(freq="quarterly"), f"{sym} 四半期決算(別方法)")
    if q is None or q.empty:
        return out
    rev = _pick(q, REVENUE_ROWS)
    gp = _pick(q, GROSS_ROWS)
    if rev is None:
        return out
    quarters = []
    for period, r in rev.dropna().sort_index().items():
        if not r:
            continue
        g = gp.get(period) if gp is not None else None
        quarters.append({
            "period": pd.Timestamp(period).strftime("%Y-%m-%d"),
            "revenue": float(r),
            "gross_margin": round(float(g) / float(r) * 100, 1) if g is not None and pd.notna(g) else None,
        })
    out["quarters"] = quarters
    if quarters:
        out["gross_margin"] = quarters[-1]["gross_margin"]
    if len(quarters) >= 5:
        out["revenue_yoy"] = round((quarters[-1]["revenue"] / quarters[-5]["revenue"] - 1) * 100, 1)
    return out


def run_daily() -> None:
    tickers = load_tickers()
    old = {}
    if FUND_JSON.exists():
        old = json.loads(FUND_JSON.read_text(encoding="utf-8")).get("data", {})
    data = {}
    for sym in tickers["ticker"]:
        print(f"業績取得: {sym}")
        d = fetch_fundamentals_one(sym)
        # 今回取れなかった項目は前回の値を残す
        data[sym] = {**old.get(sym, {}), **d}
        time.sleep(2)
    FUND_JSON.write_text(json.dumps({
        "updated": dt.datetime.now(JST).strftime("%Y-%m-%d %H:%M"),
        "data": data}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"保存: {FUND_JSON}")


# ---------------------------------------------------------------------------
# 15分ごと：株価と計算
# ---------------------------------------------------------------------------
def fetch_prices(symbols: list[str]) -> pd.DataFrame:
    raw = _retry(lambda: yf.download(symbols, period=PRICE_PERIOD, interval="1d",
                                     auto_adjust=True, progress=False, threads=True),
                 "株価", tries=3, wait=20)
    if raw is None or raw.empty:
        raise SystemExit("株価を取得できませんでした")
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    close = close.sort_index()
    missing = [s for s in symbols if s not in close.columns or close[s].dropna().empty]
    if missing:
        print("  取得できなかった銘柄:", missing)
    return close.drop(columns=[m for m in missing if m in close.columns])


def _mkt(code: str) -> str:
    """市場の区別（東証 .T、韓国 .KS など。サフィックスなしと指数は米国）"""
    return code.split(".")[-1] if "." in code and not code.startswith("^") else "US"


def _latest_by_market(prices: pd.DataFrame) -> dict[str, pd.Timestamp]:
    mx: dict[str, pd.Timestamp] = {}
    for c in prices.columns:
        s = prices[c].dropna()
        if s.empty:
            continue
        m = _mkt(c)
        mx[m] = max(mx.get(m, s.index[-1]), s.index[-1])
    return mx


def patch_stale(raw: pd.DataFrame) -> pd.DataFrame:
    """同じ市場のほかの銘柄より最新日が古い銘柄だけ、直近の株価を取り直す。"""
    mx = _latest_by_market(raw)
    stale = [c for c in raw.columns
             if raw[c].notna().any() and raw[c].dropna().index[-1] < mx[_mkt(c)]]
    if not stale:
        return raw
    print("  最新値を取り直す銘柄:", stale)
    h = _retry(lambda: yf.download(stale, period="5d", interval="1d", auto_adjust=True,
                                   progress=False, threads=True), "直近株価", tries=2, wait=10)
    if h is None or h.empty:
        return raw
    c = h["Close"] if isinstance(h.columns, pd.MultiIndex) else h
    if isinstance(c, pd.Series):
        c = c.to_frame(stale[0])
    if "Close" in c.columns and len(stale) == 1:
        c = c[["Close"]].rename(columns={"Close": stale[0]})
    c.index = pd.to_datetime(c.index).tz_localize(None) if getattr(c.index, "tz", None) else c.index
    raw = raw.combine_first(c[[s for s in stale if s in c.columns]]).sort_index()

    # それでも古い銘柄は、気配値（現在値）を市場の最新日の値として補う
    still = [c for c in stale
             if raw[c].notna().any() and raw[c].dropna().index[-1] < mx[_mkt(c)]]
    for sym in still:
        fi = _retry(lambda: yf.Ticker(sym).fast_info, f"{sym} 現在値", tries=2, wait=3)
        try:
            lp = float(fi["lastPrice"]) if fi is not None else None
        except Exception:
            lp = None
        if lp and lp > 0:
            raw.loc[mx[_mkt(sym)], sym] = lp
            print(f"  {sym}: 現在値 {lp} で補完")
        time.sleep(0.5)
    return raw.sort_index()


def compute_snapshot(prices: pd.DataFrame, tickers: pd.DataFrame, fund: dict) -> pd.DataFrame:
    rows = []
    bench = prices[BENCHMARK].dropna() if BENCHMARK in prices else None
    for _, t in tickers.iterrows():
        sym = t["ticker"]
        if sym not in prices:
            continue
        s = prices[sym].dropna()
        if len(s) < 2:
            continue
        last_year = s[s.index >= s.index[-1] - pd.Timedelta(days=365)]
        cur = s.iloc[-1]
        row = {
            "分類": t["group"], "銘柄": t["name"], "コード": sym,
            "現在値": cur,
            "前日比%": (cur / s.iloc[-2] - 1) * 100,
            "1年%": (cur / last_year.iloc[0] - 1) * 100,
            "高値から%": (cur / last_year.max() - 1) * 100,
            "SOX比1年%": None,
            "予想PER": fund.get(sym, {}).get("forward_pe"),
            "粗利率%": fund.get(sym, {}).get("gross_margin"),
            "売上前年比%": fund.get(sym, {}).get("revenue_yoy"),
            "最終取引日": s.index[-1].strftime("%m/%d"),
        }
        if bench is not None and len(bench) > 1:
            b = bench[bench.index >= last_year.index[0]]
            if len(b) > 1:
                row["SOX比1年%"] = ((1 + row["1年%"] / 100) / (b.iloc[-1] / b.iloc[0]) - 1) * 100
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # 同じ市場のほかの銘柄より最新日が古いもの＝データ未着
    mx = _latest_by_market(prices)   # 指数（SOX）も含めて市場ごとの最新日
    last = df["コード"].map(lambda c: prices[c].dropna().index[-1])
    df["_stale"] = [d < mx[_mkt(c)] for c, d in zip(df["コード"], last)]
    df.loc[df["_stale"], "最終取引日"] = df.loc[df["_stale"], "最終取引日"] + "※"
    return df


def compute_clusters(prices: pd.DataFrame, names: dict[str, str]):
    """週次リターンの相関で似た動きの銘柄をまとめる。
    市場ごとに取引時間がずれるので、日次ではなく週次で比べる。"""
    cols = [c for c in prices.columns if c != BENCHMARK]
    weekly = prices[cols].resample("W-FRI").last()
    rets = np.log(weekly).diff().iloc[-CORR_WEEKS:]
    rets = rets.loc[:, rets.notna().sum() >= 30]
    corr = rets.corr(min_periods=30)
    corr = corr.dropna(how="all").dropna(axis=1, how="all")
    corr = corr.loc[corr.index, corr.index].fillna(0)
    if len(corr) < 3:
        return None, None
    dist = (1 - corr).clip(lower=0).to_numpy(copy=True)
    np.fill_diagonal(dist, 0)
    z = linkage(squareform(dist, checks=False), method="average")
    raw_labels = fcluster(z, t=CLUSTER_DISTANCE, criterion="distance")
    order = leaves_list(z)
    syms = list(corr.index)
    # 並び順に出てきた順でグループ番号を振り直す
    remap, labels = {}, {}
    for i in order:
        lab = raw_labels[i]
        remap.setdefault(lab, len(remap) + 1)
        labels[syms[i]] = remap[lab]
    ordered = [syms[i] for i in order]
    corr_o = corr.loc[ordered, ordered]

    groups = []
    for g in sorted(set(labels.values())):
        members = [s for s in ordered if labels[s] == g]
        if len(members) > 1:
            sub = corr.loc[members, members].values
            avg = sub[np.triu_indices(len(members), 1)].mean()
        else:
            avg = None
        groups.append({"グループ": g, "銘柄数": len(members),
                       "銘柄": "、".join(names.get(s, s) for s in members),
                       "グループ内の平均相関": avg})
    return labels, (corr_o, pd.DataFrame(groups))


# ---------------------------------------------------------------------------
# グラフ・表
# ---------------------------------------------------------------------------
PLOT_CONFIG = {"displayModeBar": False, "responsive": True}


def _layout(fig: go.Figure, title: str, ytitle: str = "", height: int = 380) -> go.Figure:
    fig.update_layout(title=dict(text=title, font=dict(size=15)), height=height,
                      hovermode="x unified", template="plotly_white",
                      margin=dict(l=40, r=12, t=48, b=20),
                      legend=dict(orientation="h", y=-0.18, font=dict(size=11)),
                      yaxis_title=ytitle)
    return fig


def figs_performance(prices: pd.DataFrame, tickers: pd.DataFrame) -> list[go.Figure]:
    figs = []
    start = prices.index[-1] - pd.Timedelta(days=365)
    p = prices[prices.index >= start]
    for group, g in tickers.groupby("group", sort=False):
        fig = go.Figure()
        for _, t in g.iterrows():
            if t["ticker"] not in p:
                continue
            s = p[t["ticker"]].dropna()
            if s.empty:
                continue
            fig.add_trace(go.Scatter(x=s.index, y=(s / s.iloc[0] * 100).round(1), name=t["name"]))
        if BENCHMARK in p:
            b = p[BENCHMARK].dropna()
            fig.add_trace(go.Scatter(x=b.index, y=(b / b.iloc[0] * 100).round(1), name="SOX指数",
                                     line=dict(dash="dot", width=3, color="gray")))
        figs.append(_layout(fig, f"{group}：1年の値動き（最初=100）", "指数"))
    return figs


def fig_heatmap(corr: pd.DataFrame, names: dict[str, str]) -> go.Figure:
    labels = [names.get(s, s) for s in corr.index]
    fig = go.Figure(go.Heatmap(z=corr.values.round(2), x=labels, y=labels,
                               zmin=0, zmax=1, colorscale="Blues",
                               colorbar=dict(title="相関", thickness=10)))
    n = len(labels)
    fig.update_layout(height=max(420, 22 * n + 160), margin=dict(l=10, r=10, t=48, b=10),
                      title=dict(text="値動きの相関（濃いほど一緒に動く・週次2年）", font=dict(size=15)),
                      xaxis=dict(tickfont=dict(size=9), tickangle=-60),
                      yaxis=dict(tickfont=dict(size=9), autorange="reversed"),
                      template="plotly_white")
    return fig


def figs_industry(ind: pd.DataFrame) -> list[go.Figure]:
    figs = []
    for name, g in ind.groupby("indicator", sort=False):
        unit = g["unit"].dropna().iloc[0] if g["unit"].notna().any() else ""
        g = g.assign(date=g["date"].dt.to_period("M").dt.to_timestamp())
        s = g.groupby("date")["value"].last().sort_index()
        fig = go.Figure(go.Bar(x=s.index, y=s.values, name=f"実数（{unit}）"))
        prev = s.copy()
        prev.index = prev.index + pd.DateOffset(months=12)
        yoy = ((s / prev.reindex(s.index) - 1) * 100).dropna()
        if not yoy.empty:
            fig.add_trace(go.Scatter(x=yoy.index, y=yoy.round(1).values, name="前年同月比(%)",
                                     yaxis="y2", mode="lines+markers"))
            fig.update_layout(yaxis2=dict(overlaying="y", side="right", title="%"))
        figs.append(_layout(fig, f"{name}", unit))
    return figs


def figs_capex(cap: pd.DataFrame) -> list[go.Figure]:
    figs = []
    for company, g in cap.groupby("company", sort=False):
        unit = g["unit"].dropna().iloc[0] if g["unit"].notna().any() else ""
        fig = go.Figure(go.Bar(x=g["period"].astype(str), y=g["capex"],
                               hovertext=g["note"] if "note" in g else None))
        figs.append(_layout(fig, f"設備投資：{company}", unit, height=300))
    return figs


def _fmt(v, kind: str) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    if kind == "pct":
        cls = "up" if v > 0 else "down" if v < 0 else ""
        return f'<span class="{cls}">{v:+.1f}</span>'
    if kind == "price":
        return f"{v:,.2f}" if v < 1000 else f"{v:,.0f}"
    if kind == "num":
        return f"{v:.1f}"
    return html.escape(str(v))


def table_html(df: pd.DataFrame, kinds: dict[str, str]) -> str:
    head = "".join(f"<th onclick='sortTable(this)'>{html.escape(c)}</th>" for c in df.columns)
    body = []
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            sort_val = "" if v is None or (isinstance(v, float) and np.isnan(v)) else v
            cells.append(f"<td data-v='{html.escape(str(sort_val))}'>{_fmt(v, kinds.get(c, 'text'))}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f"<div class='tw'><table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"


# ---------------------------------------------------------------------------
# Alexa のフラッシュニュース用の要約
# ---------------------------------------------------------------------------
WATCH = ["LRCX", "ASML", "8035.T"]   # 個別に読み上げる銘柄
PAGE_URL = "https://tanaka92.github.io/semi-dashboard/"


def _speak_pct(v: float) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "不明"
    if abs(v) < 0.05:
        return "横ばい"
    return f"{abs(v):.1f}パーセント{'上昇' if v > 0 else '下落'}"


def build_alexa_feed(snap: pd.DataFrame, prices: pd.DataFrame, now: dt.datetime) -> dict:
    lines = [f"{now.month}月{now.day}日、半導体株のまとめです。"]
    if BENCHMARK in prices:
        b = prices[BENCHMARK].dropna()
        if len(b) > 1:
            lines.append(f"SOX指数は前日比{_speak_pct((b.iloc[-1] / b.iloc[-2] - 1) * 100)}。")
    fresh = snap[~snap["_stale"]] if "_stale" in snap else snap
    by_group = fresh.groupby("分類", sort=False)["前日比%"].mean()
    lines.append("分類別の平均は、" + "、".join(f"{g}が{_speak_pct(v)}" for g, v in by_group.items()) + "。")
    s = fresh.dropna(subset=["前日比%"]).sort_values("前日比%")
    if len(s) >= 2:
        top, bottom = s.iloc[-1], s.iloc[0]
        lines.append(f"最も上がったのは{top['銘柄']}で{_speak_pct(top['前日比%'])}、"
                     f"最も下がったのは{bottom['銘柄']}で{_speak_pct(bottom['前日比%'])}。")
    for sym in WATCH:
        r = snap[snap["コード"] == sym]
        if r.empty:
            continue
        r = r.iloc[0]
        if r.get("_stale", False):
            lines.append(f"{r['銘柄']}は最新の株価がまだ届いていません。")
            continue
        lines.append(f"{r['銘柄']}は前日比{_speak_pct(r['前日比%'])}、"
                     f"1年の高値から{abs(r['高値から%']):.0f}パーセント下の水準です。")
    lines.append("詳しくはダッシュボードをご覧ください。")
    return {
        "uid": f"semi-dashboard-{now.strftime('%Y%m%d%H%M')}",
        "updateDate": now.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.0Z"),
        "titleText": "半導体株のまとめ",
        "mainText": "".join(lines),
        "redirectionUrl": PAGE_URL,
    }


# ---------------------------------------------------------------------------
# ページ
# ---------------------------------------------------------------------------
PAGE_HEAD = """<!DOCTYPE html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>半導体ダッシュボード</title>
<style>
body{font-family:-apple-system,"Hiragino Sans","Yu Gothic",sans-serif;max-width:1100px;margin:0 auto;padding:12px;color:#222;font-size:15px}
h1{font-size:20px;margin:4px 0} h2{font-size:17px;margin-top:32px;border-bottom:1px solid #ddd;padding-bottom:4px}
.note{color:#666;font-size:13px} .tw{overflow-x:auto}
table{border-collapse:collapse;font-size:13px;white-space:nowrap} td,th{border:1px solid #e3e3e3;padding:4px 6px;text-align:right}
th{background:#f5f5f5;cursor:pointer;position:sticky;top:0} td:nth-child(-n+3){text-align:left}
.up{color:#0a7a3a} .down{color:#c62828}
nav a{margin-right:10px;font-size:13px}
</style>
<script>
function sortTable(th){const t=th.closest('table'),i=[...th.parentNode.children].indexOf(th),b=t.tBodies[0];
const asc=th.dataset.asc!=='1';th.dataset.asc=asc?'1':'0';
[...b.rows].sort((x,y)=>{let a=x.cells[i].dataset.v,c=y.cells[i].dataset.v;
if(a===''&&c==='')return 0;if(a==='')return 1;if(c==='')return -1;
const na=parseFloat(a),nc=parseFloat(c);if(!isNaN(na)&&!isNaN(nc))return asc?na-nc:nc-na;
return asc?a.localeCompare(c,'ja'):c.localeCompare(a,'ja');}).forEach(r=>b.appendChild(r));}
</script></head><body>"""


def run_build() -> None:
    tickers = load_tickers()
    names = dict(zip(tickers["ticker"], tickers["name"]))
    fund_doc = json.loads(FUND_JSON.read_text(encoding="utf-8")) if FUND_JSON.exists() else {}
    fund = fund_doc.get("data", {})

    print("株価を取得中…")
    raw = patch_stale(fetch_prices(list(tickers["ticker"]) + [BENCHMARK]))
    # 前日比などは各市場の実際の取引日どうしで比べるので、埋める前のデータを使う
    snap = compute_snapshot(raw, tickers, fund)
    prices = raw.ffill(limit=5)  # グラフ用：市場ごとの休場日のずれを埋める
    labels, cl = compute_clusters(prices, names)
    if labels:
        snap.insert(3, "似た動きG", snap["コード"].map(labels))

    ind = pd.read_csv(INDUSTRY_CSV, comment="#") if INDUSTRY_CSV.exists() else pd.DataFrame()
    if not ind.empty:
        ind["date"] = pd.to_datetime(ind["date"].astype(str).str.replace("/", "-"), errors="coerce")
        ind["value"] = pd.to_numeric(ind["value"], errors="coerce")
        ind = ind.dropna(subset=["date", "value"])
    cap = pd.read_csv(CAPEX_CSV, comment="#") if CAPEX_CSV.exists() else pd.DataFrame()
    if not cap.empty:
        cap["capex"] = pd.to_numeric(cap["capex"], errors="coerce")
        cap = cap.dropna(subset=["capex"])

    now_dt = dt.datetime.now(JST)
    now = now_dt.strftime("%Y-%m-%d %H:%M")
    parts = [PAGE_HEAD,
             f"<h1>半導体ダッシュボード</h1><p class='note'>最終更新 {now}（日本時間）"
             f"／業績データ {fund_doc.get('updated', '未取得')}<br>"
             "株価は無料データのため15分程度遅れることがあります。表の見出しをタップで並べ替え。</p>",
             "<nav><a href='#now'>いまの位置</a><a href='#group'>似た動き</a><a href='#price'>値動き</a>"
             "<a href='#ind'>業界指標</a><a href='#capex'>設備投資</a></nav>"]

    plot_js = {"first": True}

    def add_fig(fig: go.Figure):
        parts.append(fig.to_html(full_html=False, config=PLOT_CONFIG,
                                 include_plotlyjs="cdn" if plot_js["first"] else False))
        plot_js["first"] = False

    parts.append("<h2 id='now'>いまの位置</h2>")
    kinds = {"現在値": "price", "前日比%": "pct", "1年%": "pct", "高値から%": "pct", "SOX比1年%": "pct",
             "予想PER": "num", "粗利率%": "num", "売上前年比%": "pct"}
    parts.append(table_html(snap[[c for c in snap.columns if not c.startswith("_")]], kinds))
    parts.append("<p class='note'>現在値は各市場の通貨建て。SOX比1年%：プラスならSOX指数より強い。"
                 "似た動きG：下の「似た動き」のグループ番号。"
                 "最終取引日の※：同じ市場のほかの銘柄より古く、最新の株価がまだ届いていないもの。</p>")

    parts.append("<h2 id='group'>似た動きのグループ</h2>")
    if cl:
        corr_o, groups = cl
        parts.append(table_html(groups, {"グループ内の平均相関": "num"}))
        parts.append("<p class='note'>週次リターンの相関（直近2年）で自動的に分けています。"
                     "平均相関は1に近いほどそろって動きます。</p>")
        add_fig(fig_heatmap(corr_o, names))
    else:
        parts.append("<p class='note'>データ不足でグループ分けできませんでした。</p>")

    parts.append("<h2 id='price'>値動き（分類別）</h2>")
    for f in figs_performance(prices, tickers):
        add_fig(f)

    parts.append("<h2 id='ind'>業界指標</h2>")
    if ind.empty:
        parts.append("<p class='note'>data/industry_monthly.csv にデータがありません。</p>")
    for f in figs_industry(ind) if not ind.empty else []:
        add_fig(f)

    parts.append("<h2 id='capex'>顧客の設備投資</h2>")
    if cap.empty:
        parts.append("<p class='note'>data/customer_capex.csv にデータがありません。</p>")
    for f in figs_capex(cap) if not cap.empty else []:
        add_fig(f)

    parts.append("<p class='note'>投資判断はご自身で。データ：Yahoo Finance（yfinance）、各社発表、SIA。</p></body></html>")
    SITE_DIR.mkdir(exist_ok=True)
    (SITE_DIR / "index.html").write_text("\n".join(parts), encoding="utf-8")
    for f in (BASE / "assets").glob("*.png"):   # Alexa設定用のアイコン
        (SITE_DIR / f.name).write_bytes(f.read_bytes())
    feed = build_alexa_feed(snap, raw, now_dt)
    (SITE_DIR / "alexa.json").write_text(json.dumps(feed, ensure_ascii=False), encoding="utf-8")
    print("Alexa用要約:", feed["mainText"])
    print(f"完了: {SITE_DIR / 'index.html'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--daily", action="store_true", help="業績データを更新する")
    ap.add_argument("--build", action="store_true", help="ページを作る")
    a = ap.parse_args()
    if not (a.daily or a.build):
        a.build = True
    if a.daily:
        run_daily()
    if a.build:
        run_build()
