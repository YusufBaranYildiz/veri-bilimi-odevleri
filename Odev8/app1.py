"""Interactive early-warning bulletin for regional case signals."""

from __future__ import annotations

import base64
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
ASSET_DIR = APP_DIR / "assets"

ACCENT = "#1a6a5b"
INK = "#17231f"
PLOTLY_CONFIG = {"responsive": True, "displaylogo": False}
RISK_COLORS = {
    "Yüksek": "#b63c31",
    "Orta": "#c47a10",
    "İzle": "#8d8420",
    "Düşük": "#2f7b65",
}


@st.cache_data
def generate_synthetic_data(seed: int = 42, days: int = 365) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    regions = ["İstanbul", "Ankara", "İzmir", "Bursa", "Antalya", "Adana"]
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=days, freq="D")
    frames = []
    for index, region in enumerate(regions):
        baseline = rng.integers(20, 80)
        seasonal = 1 + 0.22 * np.sin(np.arange(days) / 365 * 2 * np.pi + index)
        cases = np.maximum(0, baseline * seasonal * rng.normal(1, 0.11, days)).round()
        if index % 2 == 0:
            start = days - int(rng.integers(20, 60))
            duration = int(rng.integers(10, 25))
            segment = cases[start : start + duration]
            cases[start : start + duration] = segment * np.linspace(1.15, 2.45, len(segment))
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "region": region,
                    "cases": cases.astype(int),
                    "population": int(rng.integers(500_000, 16_000_000)),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


@st.cache_data
def add_indicators(frame: pd.DataFrame, window: int = 7, baseline: int = 28) -> pd.DataFrame:
    parts = []
    for _, group in frame.groupby("region"):
        group = group.sort_values("date").copy()
        group["ma"] = group["cases"].rolling(window, min_periods=1).mean()
        previous = group["cases"].shift(1)
        group["baseline_mean"] = previous.rolling(baseline, min_periods=7).mean()
        group["baseline_std"] = previous.rolling(baseline, min_periods=7).std()
        group["z_score"] = (
            (group["cases"] - group["baseline_mean"]) / group["baseline_std"].replace(0, np.nan)
        ).fillna(0)
        group["weekly_change"] = (
            group["cases"].pct_change(7).replace([np.inf, -np.inf], 0).fillna(0)
        )
        parts.append(group)
    return pd.concat(parts, ignore_index=True)


def risk_level(z_score: float, weekly_change: float, high: float, medium: float) -> str:
    if z_score >= high or weekly_change >= 0.50:
        return "Yüksek"
    if z_score >= medium or weekly_change >= 0.20:
        return "Orta"
    if z_score >= medium / 2:
        return "İzle"
    return "Düşük"


def forecast_series(series: pd.Series, horizon: int = 14) -> np.ndarray:
    values = series.to_numpy(dtype=float)
    length = min(60, len(values))
    if length < 5:
        return np.repeat(values[-1] if len(values) else 0, horizon)
    coefficients = np.polyfit(np.arange(length), values[-length:], 1)
    return np.maximum(np.polyval(coefficients, np.arange(length, length + horizon)), 0)


def polish_chart(figure: go.Figure, height: int = 360) -> go.Figure:
    figure.update_layout(
        autosize=True,
        height=height,
        margin=dict(l=12, r=12, t=48, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans", color=INK, size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
        hoverlabel=dict(bgcolor="#fffaf0", bordercolor="#c9bfa9", font_color=INK),
    )
    figure.update_xaxes(showgrid=False, zeroline=False, linecolor="#cfc6b2")
    figure.update_yaxes(gridcolor="#e1dac9", zeroline=False, linecolor="#cfc6b2")
    return figure


def _asset_uri(filename: str) -> str:
    try:
        return "data:image/webp;base64," + base64.b64encode((ASSET_DIR / filename).read_bytes()).decode("ascii")
    except OSError:
        return ""


def _masthead(demo_label: str, region_count: int, record_count: int) -> None:
    city_uri = _asset_uri("outbreak_city.webp")
    photo_style = (
        f"background-image:url('{city_uri}')"
        if city_uri
        else "background:linear-gradient(150deg,#24463f,#a26a35)"
    )
    st.markdown(
        f"""
<div class="ob-topline"><span><b>Halk sağlığı bülteni</b> · haftalık erken uyarı</span><span>Sayı 07</span><span>Bölgesel vaka masa başı</span></div>
<section class="ob-mast">
  <div class="ob-mast-copy">
    <div class="ob-kicker">Erken uyarı masası · saha özeti</div>
    <h1>Salgın sinyallerini erken görün</h1>
    <p>Bölgesel vaka hareketlerini karşılaştırın, olağandışı artışları işaretleyin ve kısa vadeli trendi tek panelde izleyin.</p>
    <div class="ob-meta"><span>{escape(demo_label)}</span><span>{region_count} bölge</span><span>{record_count:,} günlük kayıt</span></div>
  </div>
  <div class="ob-photo" style="{photo_style}" role="img" aria-label="Şehir silueti">
    <div class="ob-photo-tag">Saha bülteni<b>Vaka hareketi · bölge bazlı</b></div>
  </div>
</section>
""".replace(f"{record_count:,}", f"{record_count:,}".replace(",", ".")),
        unsafe_allow_html=True,
    )


def _section_head(index: str, title: str, note: str = "") -> None:
    st.markdown(
        f'<div class="ob-section-head"><div><span class="ob-fig">{index}</span><h2>{escape(title)}</h2></div>'
        f'<span class="ob-note">{escape(note)}</span></div>',
        unsafe_allow_html=True,
    )


_CSS = r"""
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700&family=DM+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&family=Playfair+Display:wght@600;700;800&display=swap');
:root { --ob-paper:#f4efe2; --ob-card:#fbf8ef; --ob-ink:#17231f; --ob-green:#175548; --ob-red:#b23a2e; --ob-amber:#c2811f; --ob-line:#bdb29b; --ob-muted:#5a665f; }
html, body, [class*="css"], [data-testid="stAppViewContainer"] { font-family: "DM Sans", system-ui, sans-serif; }
html { scrollbar-color:#a89c84 transparent; }
.stApp { color: var(--ob-ink); background-color:#e9e3d4; background-image: repeating-linear-gradient(0deg, rgba(23,35,31,.025) 0 1px, transparent 1px 4px); }
[data-testid="stHeader"] { background: transparent; height: 0; }
[data-testid="stToolbar"], [data-testid="stToolbarActions"], [data-testid="stAppDeployButton"], [data-testid="stStatusWidget"], #MainMenu { display: none !important; }
.block-container { max-width: 1280px; padding-top: 1.0rem; padding-bottom: 3rem; }
.stApp p, .stApp li { line-height: 1.62; }
.stApp a { color: var(--ob-green); }

.ob-topline { display: flex; flex-wrap: wrap; justify-content: space-between; gap: .3rem 1.5rem; margin-top: .35rem; padding: .58rem .2rem; border-top: 4px solid var(--ob-ink); border-bottom: 1px solid var(--ob-ink); color: var(--ob-ink); font: 600 .68rem/1 "Barlow Condensed", sans-serif; letter-spacing: .16em; text-transform: uppercase; }
.ob-topline b { font-weight: 700; }
.ob-mast { display: grid; grid-template-columns: minmax(0, 1.14fr) minmax(270px, .86fr); min-height: 392px; margin-top: .7rem; background: var(--ob-card); border: 1px solid var(--ob-line); border-bottom: 3px double var(--ob-ink); box-shadow: 0 18px 38px rgba(33,35,24,.13); overflow: hidden; }
.ob-mast-copy { position: relative; padding: 1.85rem 2.15rem 1.6rem; overflow: hidden; }
.ob-mast-copy::after { content: "07"; position: absolute; right: 1.1rem; bottom: -2.2rem; color: rgba(23,35,31,.05); font: 800 10rem/1 "Playfair Display", Georgia, serif; letter-spacing: -.05em; }
.ob-kicker { color: var(--ob-red); font: 700 .72rem/1 "Barlow Condensed", sans-serif; letter-spacing: .2em; text-transform: uppercase; }
.ob-mast-copy h1 { max-width: 15ch; margin: .75rem 0 .7rem; color: var(--ob-ink); font: 800 clamp(2.7rem, 5.2vw, 4.55rem)/.94 "Playfair Display", Georgia, serif; letter-spacing: -.035em; text-wrap: balance; }
.ob-mast-copy p { max-width: 52ch; margin: 0; color: #3f4d47; font-size: .97rem; line-height: 1.66; }
.ob-meta { display: flex; flex-wrap: wrap; gap: .42rem; margin-top: 1.25rem; }
.ob-meta span { padding: .36rem .62rem; border: 1px solid #a5b3a8; background: #fefcf5; color: #2d4940; font: 600 .63rem/1 "IBM Plex Mono", monospace; letter-spacing: .06em; text-transform: uppercase; }
.ob-photo { position: relative; background-size: cover; background-position: center; border-left: 1px solid var(--ob-line); filter: saturate(.86) contrast(1.03); }
.ob-photo::after { content: ""; position: absolute; inset: 0; background: linear-gradient(160deg, rgba(15,35,29,.05), rgba(15,35,29,.46)); }
.ob-photo-tag { position: absolute; z-index: 1; left: 1rem; bottom: 1rem; padding: .68rem .85rem; background: #f8f3e6; color: var(--ob-ink); border-left: 4px solid var(--ob-red); box-shadow: 4px 4px 0 rgba(15,35,29,.3); font: 600 .6rem/1.3 "IBM Plex Mono", monospace; letter-spacing: .1em; text-transform: uppercase; }
.ob-photo-tag b { display: block; margin-top: .22rem; font: 700 1.02rem/1.15 "Playfair Display", Georgia, serif; letter-spacing: 0; text-transform: none; }

.ob-banner { margin: 1rem 0 .2rem; padding: .85rem 1rem; background: #fff5df; border: 1px solid #dbc192; border-left: 6px solid var(--ob-amber); color: #5b4522; font-size: .88rem; line-height: 1.55; }
.ob-banner b { color: #3e2f16; }
.ob-metrics { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); margin: 1.1rem 0 .4rem; border-top: 3px solid var(--ob-ink); border-bottom: 1px solid var(--ob-line); background: rgba(251,248,239,.78); }
.ob-metric { padding: .85rem .95rem; border-right: 1px solid var(--ob-line); }
.ob-metric:last-child { border-right: 0; }
.ob-metric span { display: block; color: var(--ob-muted); font: 700 .63rem/1.2 "Barlow Condensed", sans-serif; letter-spacing: .14em; text-transform: uppercase; }
.ob-metric strong { display: block; margin: .3rem 0 .15rem; color: var(--ob-ink); font: 800 clamp(1.7rem, 3vw, 2.35rem)/1 "Playfair Display", Georgia, serif; letter-spacing: -.02em; }
.ob-metric small { color: var(--ob-muted); font-size: .72rem; }
.ob-metric.is-high strong { color: var(--ob-red); }

.ob-section-head { display: flex; justify-content: space-between; align-items: baseline; gap: 1rem; margin: 1.55rem 0 .65rem; padding-top: .6rem; border-top: 2px solid var(--ob-ink); }
.ob-section-head > div { display: flex; align-items: baseline; gap: .75rem; }
.ob-fig { color: var(--ob-red); font: 600 .67rem/1 "IBM Plex Mono", monospace; letter-spacing: .1em; text-transform: uppercase; white-space: nowrap; }
.ob-section-head h2 { margin: 0; color: var(--ob-ink); font: 700 clamp(1.5rem, 2.4vw, 2rem)/1.05 "Playfair Display", Georgia, serif; letter-spacing: -.015em; }
.ob-note { color: var(--ob-muted); font: 600 .62rem/1.2 "IBM Plex Mono", monospace; letter-spacing: .08em; text-transform: uppercase; text-align: right; }
[data-testid="stPlotlyChart"] { background: var(--ob-card); border: 1px solid var(--ob-line); padding: .4rem .5rem .2rem; box-shadow: 5px 5px 0 #d8cfbb; }
[data-testid="stDataFrame"] { border: 1px solid var(--ob-line); }
.ob-panel-note { margin: .2rem 0 1rem; color: var(--ob-muted); font-size: .86rem; }
[data-testid="stExpander"] { border-radius: 0 !important; border-color: var(--ob-line) !important; background: rgba(251,248,239,.72); }
[data-testid="stDownloadButton"] button { border-radius: 0 !important; background: var(--ob-ink); color: #faf4e4; border-color: var(--ob-ink); font-weight: 600; }
[data-testid="stCaptionContainer"] { color: var(--ob-muted); font-family: "IBM Plex Mono", monospace; font-size: .7rem; }
[data-testid="stAlert"] { border-radius: 0; }
[data-testid="stSidebar"] { background: #e7e1d1; border-right: 1px solid #b9ad95; }
[data-testid="stSidebar"] h3 { color: var(--ob-ink); font-family: "Barlow Condensed", sans-serif; letter-spacing: .1em; text-transform: uppercase; }
.ob-empty { margin-top: 1rem; padding: 2rem; background: var(--ob-card); border: 1px solid var(--ob-line); border-top: 5px solid var(--ob-red); box-shadow: 7px 7px 0 #d8cfbb; }
.ob-empty h1 { margin: 0 0 .5rem; font: 800 2.4rem/1 "Playfair Display", Georgia, serif; }
.ob-empty p { margin: 0; color: var(--ob-muted); }
@media (max-width: 860px) {
  .ob-mast { grid-template-columns: 1fr; }
  .ob-mast-copy { padding: 1.45rem 1.2rem 1.3rem; }
  .ob-mast-copy h1 { font-size: clamp(2.35rem, 10vw, 3.25rem); }
  .ob-photo { min-height: 205px; border-left: 0; border-top: 1px solid var(--ob-line); }
  .ob-metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .ob-metric:nth-child(2) { border-right: 0; }
  .ob-metric:nth-child(-n+2) { border-bottom: 1px solid var(--ob-line); }
  .ob-section-head { flex-direction: column; gap: .2rem; }
  .ob-note { text-align: left; }
}
@media (max-width: 540px) {
  .block-container { padding-left: .8rem; padding-right: .8rem; }
  .ob-topline { font-size: .6rem; gap: .25rem .8rem; }
  .ob-metrics { grid-template-columns: 1fr; }
  .ob-metric { border-right: 0; border-bottom: 1px solid var(--ob-line); }
  .ob-metric:last-child { border-bottom: 0; }
}
"""

st.set_page_config(
    page_title="Salgın erken uyarı paneli",
    page_icon=":material/monitoring:",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown(f"<style>{_CSS}</style>", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### Veri kaynağı")
    uploaded = st.file_uploader(
        "CSV yükle",
        type=["csv"],
        help="Beklenen sütunlar: date, region, cases. İsteğe bağlı olarak population sütunu eklenebilir.",
    )
    if uploaded is None:
        raw = generate_synthetic_data()
        demo_mode = True
    else:
        try:
            raw = pd.read_csv(uploaded)
            raw.columns = [str(column).strip().lower() for column in raw.columns]
            required = {"date", "region", "cases"}
            if not required.issubset(raw.columns):
                missing = ", ".join(sorted(required - set(raw.columns)))
                st.error(f"Eksik sütunlar: {missing}")
                st.stop()
            raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
            raw["cases"] = pd.to_numeric(raw["cases"], errors="coerce")
            raw["region"] = raw["region"].astype(str).str.strip()
            raw = raw.dropna(subset=["date", "region", "cases"]).copy()
            if raw.empty:
                st.error("Dosyada işlenebilir satır bulunamadı.")
                st.stop()
            demo_mode = False
        except pd.errors.ParserError:
            st.error("CSV dosyası okunamadı. Ayırıcı ve dosya kodlamasını kontrol edin.")
            st.stop()

    st.markdown("### Görünüm")
    all_regions = sorted(raw["region"].unique())
    selected_regions = st.multiselect("Bölgeler", all_regions, default=all_regions[:3])
    minimum_date = raw["date"].min().date()
    maximum_date = raw["date"].max().date()
    selected_dates = st.date_input(
        "Tarih aralığı",
        value=(minimum_date, maximum_date),
        min_value=minimum_date,
        max_value=maximum_date,
    )

    st.markdown("### Alarm eşikleri")
    high_threshold = st.slider("Yüksek risk z-eşiği", 1.5, 5.0, 3.0, 0.1)
    medium_threshold = st.slider("Orta risk z-eşiği", 1.0, 3.0, 2.0, 0.1)
    window = st.slider("Hareketli ortalama", 3, 14, 7, help="Gün cinsinden pencere.")
    baseline = st.slider("Baz periyot", 14, 60, 28, help="Gün cinsinden geriye dönük karşılaştırma aralığı.")
    horizon = st.slider("Tahmin ufku", 7, 30, 14, help="Gün cinsinden ileriye dönük trend ufku.")
    st.caption("Varsayılan eşikler gösterim ve karşılaştırma içindir.")

if not selected_regions:
    selected_regions = all_regions[:3]

frame = raw.copy()
if len(selected_dates) == 2:
    frame = frame[
        (frame["date"].dt.date >= selected_dates[0]) & (frame["date"].dt.date <= selected_dates[1])
    ]
frame = frame[frame["region"].isin(selected_regions)]
if frame.empty:
    st.markdown(
        '<div class="ob-empty"><h1>Seçili aralıkta veri yok</h1>'
        '<p>Tarih aralığını veya bölge seçimini genişletin.</p></div>',
        unsafe_allow_html=True,
    )
    st.stop()

frame = add_indicators(frame, window=window, baseline=baseline)
latest = frame.sort_values("date").groupby("region", as_index=False).tail(1).copy()
latest["risk"] = [
    risk_level(z_score, weekly_change, high_threshold, medium_threshold)
    for z_score, weekly_change in zip(latest["z_score"], latest["weekly_change"])
]

high_count = int((latest["risk"] == "Yüksek").sum())
demo_label = "Demo veri" if demo_mode else "Yüklenen CSV"
_masthead(demo_label, int(frame["region"].nunique()), int(len(frame)))

if demo_mode:
    st.markdown(
        '<div class="ob-banner"><b>Gösterim verisi kullanılıyor.</b> Grafikler 365 günlük sentetik bir vaka serisinden üretiliyor. '
        'Kendi verinizi sol panelden yükleyerek aynı analiz akışını çalıştırabilirsiniz.</div>',
        unsafe_allow_html=True,
    )

st.markdown(
    '<div class="ob-metrics">'
    f'<div class="ob-metric"><span>Toplam vaka</span><strong>{int(frame["cases"].sum()):,}</strong><small>Seçili dönem</small></div>'
    f'<div class="ob-metric"><span>Son gün</span><strong>{int(latest["cases"].sum()):,}</strong><small>Bölgeler toplamı</small></div>'
    f'<div class="ob-metric{" is-high" if high_count else ""}"><span>Yüksek risk</span><strong>{high_count}</strong><small>Bölge sayısı</small></div>'
    f'<div class="ob-metric"><span>En yüksek z-skoru</span><strong>{latest["z_score"].max():.2f}</strong><small>Son gözlem</small></div>'
    '</div>'.replace(",", "."),
    unsafe_allow_html=True,
)

_section_head("Şekil 01", "Vaka hareketi", "Hareketli ortalama · bölge karşılaştırması")
line = px.line(
    frame,
    x="date",
    y="ma",
    color="region",
    labels={"date": "Tarih", "ma": f"{window} günlük ortalama", "region": "Bölge"},
    color_discrete_sequence=["#176b56", "#3b719f", "#a26a35", "#7c5d9d", "#ab4b45", "#5b7f37"],
)
line.update_traces(line=dict(width=2.2))
polish_chart(line, height=370)
st.plotly_chart(line, width="stretch", config=PLOTLY_CONFIG)

_section_head("Şekil 02", "Güncel bölge sinyalleri", "z-skoru · alarm eşikleri")
bar_data = latest.sort_values("z_score", ascending=False).copy()
bar = px.bar(
    bar_data,
    x="region",
    y="z_score",
    color="risk",
    color_discrete_map=RISK_COLORS,
    labels={"region": "Bölge", "z_score": "z-skoru", "risk": "Risk"},
)
bar.add_hline(y=medium_threshold, line_dash="dot", line_color="#c47a10", annotation_text="Orta eşik")
bar.add_hline(y=high_threshold, line_dash="dot", line_color="#b63c31", annotation_text="Yüksek eşik")
polish_chart(bar, height=330)
st.plotly_chart(bar, width="stretch", config=PLOTLY_CONFIG)

_section_head("Cetvel 01", "Bölge sinyal özeti", "Son gözlem · risk sınıfı")
st.markdown(
    '<p class="ob-panel-note">Son günün vaka sayısı, hareketli ortalama, z-skoru ve haftalık değişimi.</p>',
    unsafe_allow_html=True,
)
table = latest[["region", "date", "cases", "ma", "z_score", "weekly_change", "risk"]].copy()
table["weekly_change"] = (table["weekly_change"] * 100).round(1)
table["z_score"] = table["z_score"].round(2)
table["ma"] = table["ma"].round(1)
table.columns = ["Bölge", "Tarih", "Son vaka", "Hareketli ortalama", "z-skoru", "Haftalık değişim (%)", "Risk"]
st.dataframe(table.sort_values("z-skoru", ascending=False), width="stretch", hide_index=True)

_section_head("Ek 01", "Tahmin ve veri", "Kısa vadeli trend · indirilebilir kayıt")
with st.expander("Kısa vadeli trend tahmini"):
    selected_region = st.selectbox("Bölge", sorted(frame["region"].unique()), key="forecast_region")
    history = frame[frame["region"] == selected_region].sort_values("date").tail(90)
    forecast = forecast_series(history["cases"], horizon)
    future_dates = pd.date_range(history["date"].max() + pd.Timedelta(days=1), periods=horizon)
    forecast_figure = go.Figure()
    forecast_figure.add_trace(
        go.Scatter(x=history["date"], y=history["cases"], name="Gözlenen", mode="lines", line=dict(color=ACCENT, width=2))
    )
    forecast_figure.add_trace(
        go.Scatter(
            x=future_dates,
            y=forecast,
            name="Trend tahmini",
            mode="lines",
            line=dict(color="#a26a35", width=2, dash="dash"),
        )
    )
    polish_chart(forecast_figure, height=330)
    st.plotly_chart(forecast_figure, width="stretch", config=PLOTLY_CONFIG)
    st.caption("Tahmin, son 60 günün doğrusal trendine dayanır. Nedensel bir salgın modeli değildir.")

with st.expander("Filtrelenmiş veriyi indir"):
    st.download_button(
        "CSV indir",
        frame.sort_values(["region", "date"]).to_csv(index=False).encode("utf-8-sig"),
        "erken_uyari_verisi.csv",
        "text/csv",
    )

st.caption("Bu panel araştırma ve gösterim amaçlıdır. Alarm eşikleri yerel epidemiyolojik koşullara göre yeniden değerlendirilmelidir.")
