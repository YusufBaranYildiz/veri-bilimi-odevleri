"""Malaria cell-image classifier presented as a microscopy slide and lab report."""

from __future__ import annotations

import base64
import os
from html import escape
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
ASSET_DIR = PROJECT_DIR / "assets"

IMG_SIZE = (128, 128)
CLASS_NAMES = ("Parasitized", "Uninfected")
MODEL_CANDIDATES = (
    PROJECT_DIR / "malaria_model_TLv2.h5",
    APP_DIR / "malaria_model_TLv2.h5",
)
MODEL_REPO = os.getenv("MODEL_REPO", "").strip()
MODEL_FILE = os.getenv("MODEL_FILE", "malaria_model_TLv2.h5").strip()


@st.cache_resource(show_spinner="Model hazırlanıyor")
def load_model(model_path: str):
    from tensorflow import keras

    return keras.models.load_model(model_path, compile=False)


@st.cache_resource(show_spinner="Model deposundan indiriliyor")
def download_model(repo_id: str, filename: str) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=repo_id, filename=filename)


def find_model() -> Path | None:
    configured = os.getenv("MODEL_PATH", "").strip()
    if configured and Path(configured).is_file():
        return Path(configured)
    for candidate in MODEL_CANDIDATES:
        if candidate.is_file():
            return candidate
    if MODEL_REPO:
        return Path(download_model(MODEL_REPO, MODEL_FILE))
    return None


def prepare_image(image: Image.Image) -> np.ndarray:
    image = ImageOps.exif_transpose(image).convert("RGB")
    return np.asarray(image.resize(IMG_SIZE, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0


def _asset_uri(filename: str) -> str:
    try:
        return "data:image/webp;base64," + base64.b64encode((ASSET_DIR / filename).read_bytes()).decode("ascii")
    except OSError:
        return ""


def _probability_bars(probabilities: np.ndarray) -> str:
    rows = []
    for label, value in zip(CLASS_NAMES, probabilities):
        pct = float(value) * 100
        alert = " mal-alert-row" if label == "Parasitized" else ""
        color = "#9c2f2a" if label == "Parasitized" else "#17695a"
        rows.append(
            f'<div class="mal-bar-row{alert}"><span class="mal-bar-name">{escape(label)}</span>'
            f'<span class="mal-bar-track"><i style="width:{max(1.5, pct):.2f}%;background:{color}"></i></span>'
            f'<b>%{pct:.1f}</b></div>'
        )
    return '<div class="mal-bars">' + "".join(rows) + "</div>"


_CSS = r"""
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700&family=Baskervville:ital@0;1&family=IBM+Plex+Mono:wght@400;500;600&display=swap');
:root { --mal-ink:#122a2c; --mal-deep:#0d3536; --mal-paper:#f8f6ef; --mal-mist:#e9efec; --mal-teal:#1c6f63; --mal-ox:#9c2f2a; --mal-line:#b9c8c2; }
html { scrollbar-color:#93a9a2 transparent; }
.stApp {
  color: var(--mal-ink);
  background-color: var(--mal-mist);
  background-image:
    linear-gradient(rgba(18,42,44,.045) 1px, transparent 1px),
    linear-gradient(90deg, rgba(18,42,44,.045) 1px, transparent 1px);
  background-size: 36px 36px;
}
[data-testid="stHeader"] { background: transparent; height: 0; }
[data-testid="stToolbar"], [data-testid="stToolbarActions"], [data-testid="stAppDeployButton"], [data-testid="stStatusWidget"], #MainMenu { display: none !important; }
.block-container { max-width: 1240px; padding-top: 1.0rem; padding-bottom: 3rem; }
.stApp p, .stApp li { line-height: 1.64; }
.stApp a { color: inherit; }

.mal-ticker { display: flex; flex-wrap: wrap; gap: .35rem 2rem; align-items: center; margin-top: .35rem; padding: .55rem .85rem; background: var(--mal-deep); color: #e5efe9; font: 600 .68rem/1 "Barlow Condensed", sans-serif; letter-spacing: .18em; text-transform: uppercase; }
.mal-ticker b { color: #f0b9a8; font-weight: 700; }
.mal-stage { display: grid; grid-template-columns: minmax(0, 1.14fr) minmax(280px, .86fr); min-height: 456px; background: var(--mal-deep); border: 1px solid #092527; border-top: 0; color: #f2f7f2; box-shadow: 0 24px 48px rgba(13,42,42,.18); overflow: hidden; }
.mal-copy { position: relative; padding: 2.2rem 2.3rem 1.85rem; overflow: hidden; }
.mal-copy::after { content: "128"; position: absolute; right: 1rem; bottom: -2.4rem; font: 400 9.6rem/1 "Baskervville", Georgia, serif; color: rgba(243,249,242,.055); letter-spacing: -.04em; }
.mal-kicker { display: inline-flex; align-items: center; gap: .7rem; color: #9ed2c4; font: 600 .7rem/1 "IBM Plex Mono", monospace; letter-spacing: .16em; text-transform: uppercase; }
.mal-kicker::before { content: ""; width: 30px; height: 2px; background: currentColor; }
.mal-copy h1 { max-width: 15ch; margin: 1.05rem 0 .85rem; color: #f9fcf5; font: 400 clamp(2.9rem, 5.3vw, 4.75rem)/.95 "Baskervville", Georgia, serif; letter-spacing: -.025em; text-wrap: balance; }
.mal-copy p { max-width: 49ch; margin: 0; color: #c8ded6; font-size: .97rem; line-height: 1.68; }
.mal-meta { display: flex; flex-wrap: wrap; gap: .45rem; margin-top: 1.35rem; }
.mal-meta span { padding: .37rem .62rem; border: 1px solid rgba(158,210,196,.42); color: #d6ece4; font: 600 .63rem/1 "IBM Plex Mono", monospace; letter-spacing: .07em; text-transform: uppercase; }
.mal-photo { position: relative; background-size: cover; background-position: center; border-left: 1px solid rgba(219,239,231,.18); }
.mal-photo::after { content: ""; position: absolute; inset: 0; background: linear-gradient(160deg, rgba(9,37,39,.06), rgba(9,37,39,.42)); }
.mal-slide-tag { position: absolute; z-index: 1; right: 1rem; top: 1rem; padding: .75rem .85rem; background: rgba(248,246,239,.94); color: #16383a; border: 1px solid #a9c0b9; font: 600 .62rem/1.35 "IBM Plex Mono", monospace; letter-spacing: .07em; text-transform: uppercase; box-shadow: 4px 4px 0 rgba(7,31,33,.28); }
.mal-slide-tag b { display: block; margin-top: .25rem; color: var(--mal-ox); font: 600 .92rem/1 "Baskervville", Georgia, serif; letter-spacing: 0; text-transform: none; }
.mal-slide-note { position: absolute; z-index: 1; left: 1rem; bottom: 1rem; padding: .55rem .72rem; background: rgba(13,53,54,.84); color: #d8ece4; border-left: 3px solid #9ed2c4; font: 600 .62rem/1.25 "Barlow Condensed", sans-serif; letter-spacing: .14em; text-transform: uppercase; }

.mal-work-title { display: flex; justify-content: space-between; align-items: baseline; gap: 1rem; margin: 1.15rem 0 .55rem; padding-bottom: .5rem; border-bottom: 2px solid var(--mal-ink); }
.mal-work-title h2 { margin: 0; color: var(--mal-ink); font: 400 1.5rem/1 "Baskervville", Georgia, serif; letter-spacing: -.01em; }
.mal-work-title span { color: #527069; font: 600 .63rem/1 "IBM Plex Mono", monospace; letter-spacing: .1em; text-transform: uppercase; }
.st-key-malaria_upload [data-testid="stFileUploaderDropzone"] { min-height: 152px !important; padding: 1.1rem !important; border-radius: 0 !important; border: 2px dashed #5d8880 !important; background: var(--mal-paper) !important; box-shadow: 6px 6px 0 #c9d8d2; }
.st-key-malaria_upload [data-testid="stFileUploaderDropzone"]:hover { border-color: var(--mal-ox) !important; }
.st-key-malaria_upload [data-testid="stFileUploaderDropzone"] button { border-radius: 0 !important; background: var(--mal-deep) !important; color: #f3f8f2 !important; border: 1px solid var(--mal-deep) !important; font-weight: 600; }

.mal-report { min-height: 248px; padding: 1.3rem 1.45rem; background: var(--mal-paper); border: 1px solid var(--mal-line); border-top: 7px solid var(--mal-teal); box-shadow: 7px 7px 0 #c9d8d2; }
.mal-report.is-alert { border-top-color: var(--mal-ox); }
.mal-report-head { display: flex; justify-content: space-between; gap: 1rem; padding-bottom: .55rem; border-bottom: 1px dashed #a9bdb6; color: #55716a; font: 600 .63rem/1.3 "IBM Plex Mono", monospace; letter-spacing: .1em; text-transform: uppercase; }
.mal-report-head b { color: var(--mal-ink); font-weight: 600; }
.mal-report h2 { margin: .8rem 0 .25rem; color: var(--mal-deep); font: 400 clamp(2.5rem, 4.8vw, 3.7rem)/.94 "Baskervville", Georgia, serif; letter-spacing: -.02em; }
.mal-report.is-alert h2 { color: var(--mal-ox); }
.mal-report .mal-sub { color: var(--mal-ink); font-weight: 600; font-size: .95rem; }
.mal-report .mal-desc { margin: .35rem 0 .75rem; color: #536c66; font-size: .88rem; line-height: 1.56; }
.mal-conf { display: inline-flex; align-items: baseline; gap: .5rem; margin-bottom: .8rem; color: #5a746d; font: 600 .65rem/1 "IBM Plex Mono", monospace; letter-spacing: .08em; text-transform: uppercase; }
.mal-conf strong { color: var(--mal-deep); font: 400 1.45rem/1 "Baskervville", Georgia, serif; letter-spacing: 0; }
.mal-bars { display: grid; gap: .5rem; }
.mal-bar-row { display: grid; grid-template-columns: minmax(96px, 1.1fr) minmax(76px, 1.6fr) 56px; gap: .6rem; align-items: center; font-size: .79rem; color: #29423f; }
.mal-bar-name { overflow-wrap: anywhere; }
.mal-bar-track { display: block; height: 7px; background: #dce7e2; overflow: hidden; }
.mal-bar-track i { display: block; height: 100%; }
.mal-bar-row b { text-align: right; font: 600 .72rem/1 "IBM Plex Mono", monospace; }
.mal-alert-note { margin-top: .8rem; padding-top: .65rem; border-top: 1px dashed #a9bdb6; color: var(--mal-ox); font-weight: 600; font-size: .83rem; }
.mal-empty { min-height: 248px; display: flex; flex-direction: column; justify-content: center; padding: 1.4rem 1.5rem; background: var(--mal-paper); border: 1px solid var(--mal-line); border-top: 7px solid var(--mal-deep); box-shadow: 7px 7px 0 #c9d8d2; }
.mal-empty-kicker { color: var(--mal-teal); font: 600 .64rem/1 "IBM Plex Mono", monospace; letter-spacing: .12em; text-transform: uppercase; }
.mal-empty h2 { margin: .6rem 0 .45rem; color: var(--mal-deep); font: 400 clamp(2rem, 3.5vw, 2.7rem)/.98 "Baskervville", Georgia, serif; letter-spacing: -.015em; }
.mal-empty p { max-width: 44ch; margin: 0; color: #56706a; font-size: .9rem; line-height: 1.6; }
.st-key-malaria_preview [data-testid="stImage"] img { display: block; width: 100%; border: 7px solid #fbfaf4 !important; outline: 1px solid #a8bcb5; box-shadow: 6px 6px 0 #c9d8d2; border-radius: 0 !important; }
.mal-strip { display: grid; grid-template-columns: repeat(4, 1fr); margin: 1.2rem 0 .9rem; border-top: 2px solid var(--mal-deep); border-bottom: 1px solid var(--mal-line); }
.mal-strip > div { padding: .78rem .8rem; border-right: 1px solid #c5d4ce; }
.mal-strip > div:last-child { border-right: 0; }
.mal-strip span { display: block; color: #58736c; font: 600 .6rem/1.3 "IBM Plex Mono", monospace; letter-spacing: .08em; text-transform: uppercase; }
.mal-strip strong { display: block; margin-top: .28rem; color: var(--mal-deep); font: 400 1.25rem/1.1 "Baskervville", Georgia, serif; }
.mal-section { display: flex; justify-content: space-between; align-items: baseline; gap: 1rem; margin: 1.35rem 0 .6rem; padding-bottom: .5rem; border-bottom: 1px solid #9bb3ac; }
.mal-section h2 { margin: 0; color: var(--mal-deep); font: 400 1.6rem/1 "Baskervville", Georgia, serif; }
.mal-section span { color: #5a746d; font: 600 .62rem/1 "IBM Plex Mono", monospace; letter-spacing: .1em; text-transform: uppercase; }
.mal-classes { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1rem; }
.mal-class { padding: 1.1rem 1.25rem; background: var(--mal-paper); border: 1px solid var(--mal-line); border-left: 6px solid var(--mal-teal); }
.mal-class.is-alert { border-left-color: var(--mal-ox); }
.mal-class b { color: #55716a; font: 600 .62rem/1.3 "IBM Plex Mono", monospace; letter-spacing: .1em; text-transform: uppercase; }
.mal-class h3 { margin: .35rem 0 .35rem; color: var(--mal-deep); font: 400 1.55rem/1 "Baskervville", Georgia, serif; }
.mal-class p { margin: 0; color: #566f69; font-size: .87rem; line-height: 1.56; }
.mal-note { margin-top: 1rem; padding: .9rem 1rem; background: #fff6ef; border-left: 5px solid var(--mal-ox); color: #6d3a34; font-size: .86rem; }
[data-testid="stCaptionContainer"] { color: #5b746e; font-family: "IBM Plex Mono", monospace; font-size: .7rem; }
[data-testid="stAlert"] { border-radius: 0; }
[data-testid="stExpander"] { border-radius: 0 !important; border-color: var(--mal-line) !important; background: rgba(248,246,239,.6); }
[data-testid="stSidebar"] { background: #163f40; color: #eef6f0; border-right: 1px solid #092527; }
[data-testid="stSidebar"] h3, [data-testid="stSidebar"] p, [data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: #d7e9e2 !important; }
@media (max-width: 820px) {
  .mal-stage { grid-template-columns: 1fr; }
  .mal-copy { padding: 1.5rem 1.25rem 1.35rem; }
  .mal-copy h1 { font-size: clamp(2.55rem, 11vw, 3.4rem); }
  .mal-photo { min-height: 230px; border-left: 0; border-top: 1px solid rgba(219,239,231,.18); }
  .mal-strip { grid-template-columns: repeat(2, 1fr); }
  .mal-strip > div:nth-child(2) { border-right: 0; }
}
@media (max-width: 560px) {
  .block-container { padding-left: .8rem; padding-right: .8rem; }
  .mal-work-title { flex-direction: column; gap: .25rem; }
  .mal-classes { grid-template-columns: 1fr; }
  .mal-bar-row { grid-template-columns: minmax(84px, 1fr) minmax(60px, 1.2fr) 48px; font-size: .74rem; }
}
"""

st.set_page_config(
    page_title="Sıtma hücresi taraması",
    page_icon=":material/biotech:",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown(f"<style>{_CSS}</style>", unsafe_allow_html=True)

_smear_uri = _asset_uri("malaria_smear.webp")
_photo_style = (
    f"background-image:url('{_smear_uri}')"
    if _smear_uri
    else "background:linear-gradient(150deg,#2b6163,#b78e7e)"
)
st.markdown(
    f"""
<div class="mal-ticker"><span><b>Hematoloji laboratuvarı</b> · yayma arşivi</span><span>Lam no. 128</span><span>İnce yayma · ikili tarama</span><span><b>İnceleme açık</b></span></div>
<section class="mal-stage">
  <div class="mal-copy">
    <div class="mal-kicker">Mikroskop defteri · lam 128</div>
    <h1>Kan yaymasından sıtma taraması</h1>
    <p>Bir kan yayması görselini yükleyin. CNN modeli görselde sıtma parazitine ait hücre görünümü olup olmadığını tahmin eder.</p>
    <div class="mal-meta"><span>128 × 128 giriş</span><span>VGG16 transfer learning</span><span>İkili sınıflandırma</span></div>
  </div>
  <div class="mal-photo" style="{_photo_style}" role="img" aria-label="Kan yayması mikroskop görüntüsü">
    <div class="mal-slide-tag">Preparat<b>Lam no. 128</b></div>
    <div class="mal-slide-note">Kan yayması · mikroskop alanı</div>
  </div>
</section>
""",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### Görsel kalitesi")
    confidence_threshold = st.slider(
        "Düşük güven eşiği",
        min_value=0.50,
        max_value=0.95,
        value=0.70,
        step=0.01,
        help="En yüksek sınıf olasılığı bu değerin altında kaldığında ek uyarı gösterilir.",
    )
    st.markdown("### Model")
    st.caption("Tercih edilen model: malaria_model_TLv2.h5")
    if MODEL_REPO:
        st.caption(f"Hugging Face deposu: {MODEL_REPO}")
    else:
        st.caption("Dağıtımda MODEL_REPO ortam değişkenini Hugging Face model deposuna bağlayın.")
    st.markdown("### Veri")
    st.caption("Kan yayması görseli yalnızca bu oturum içinde işlenir ve harici bir servise gönderilmez.")
    st.markdown("### Sınırlar")
    st.caption("Eğitim verisi kan yayması mikroskop görüntüleriyle sınırlıdır. Fotoğraf kalitesi, boyama ve büyütme farkları doğruluğu değiştirir.")

left, right = st.columns([0.92, 1.08], gap="large")

with left:
    st.markdown(
        '<div class="mal-work-title"><h2>Lamı masaya bırakın</h2><span>JPG / PNG · tek yayma</span></div>',
        unsafe_allow_html=True,
    )
    uploaded = st.file_uploader(
        "JPG veya PNG yükleyin",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
        key="malaria_upload",
        help="Tek hücreyi veya kısa bir kan yayması alanını içeren net bir görsel kullanın.",
    )
    image = None
    if uploaded is not None:
        try:
            image = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
            with st.container(key="malaria_preview"):
                st.image(image, width="stretch", alt="Yüklenen kan yayması görseli")
            st.caption(f"{uploaded.name} · {image.width} × {image.height} piksel")
        except Exception:
            st.error("Görsel açılamadı. JPG veya PNG biçiminde geçerli bir dosya yükleyin.")
    else:
        st.caption("Tek bir hücre veya kısa bir yayma alanını dengeli ışıkta ve düşük bulanıklıkla yükleyin.")

with right:
    st.markdown(
        '<div class="mal-work-title"><h2>Tarama raporu</h2><span>Lam 128 · ön değerlendirme</span></div>',
        unsafe_allow_html=True,
    )
    if image is None:
        st.markdown(
            '<section class="mal-empty"><div class="mal-empty-kicker">Rapor bekleniyor</div>'
            '<h2>Lam masada bekliyor.</h2>'
            '<p>Soldan bir kan yayması görseli yükleyin. Model sınıf olasılıklarını ve tahmin güvenini bu rapora işleyecek.</p></section>',
            unsafe_allow_html=True,
        )
    else:
        try:
            model_path = find_model()
            if model_path is None:
                st.error("Model dosyası bulunamadı. MODEL_PATH veya MODEL_REPO ayarlayın.")
                st.stop()
            model = load_model(str(model_path))
            batch = prepare_image(image)[None, ...]
            raw_probability = float(model.predict(batch, verbose=0).reshape(-1)[0])
            probabilities = np.array([1.0 - raw_probability, raw_probability], dtype=np.float32)
            class_index = int(np.argmax(probabilities))
            confidence = float(probabilities[class_index])
            infected = class_index == 0
            label = "Parasitized" if infected else "Uninfected"
            description = (
                "Görselde parazitle ilişkilendirilen hücre görünümü daha olası. Bu sonuç bir ön tarama çıktısıdır."
                if infected
                else "Görsel, sağlıklı hücre görünümüne daha yakın sınıflandırıldı. Bu sonuç tek başına tanı yerine geçmez."
            )
            alert_class = " is-alert" if infected else ""
            alert_note = (
                '<div class="mal-alert-note">Düşük güven kaydı · Daha net bir görselle veya farklı bir hücre alanıyla yeniden deneyin.</div>'
                if confidence < confidence_threshold
                else ""
            )
            st.markdown(
                f'<section class="mal-report{alert_class}"><div class="mal-report-head"><b>Tarama raporu</b><span>Lam no. 128</span></div>'
                f'<h2>{label}</h2><div class="mal-sub">{"Sıtma belirtisi" if infected else "Parazit görünümü saptanmadı"}</div>'
                f'<p class="mal-desc">{description}</p>'
                f'<div class="mal-conf"><strong>%{confidence * 100:.1f}</strong><span>tahmin güveni</span></div>'
                f'{_probability_bars(probabilities)}{alert_note}</section>',
                unsafe_allow_html=True,
            )
        except Exception:
            st.error("Model bu görseli işleyemedi. Model dosyasının bu mimariyle uyumlu olduğunu kontrol edin.")

st.markdown(
    '<div class="mal-strip"><div><span>Giriş</span><strong>128 × 128</strong></div>'
    '<div><span>Ölçekleme</span><strong>1 / 255</strong></div><div><span>Omurga</span><strong>VGG16</strong></div>'
    '<div><span>Çıkış</span><strong>Sigmoid</strong></div></div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="mal-section"><h2>Sınıf cetveli</h2><span>İki sınıf · model kapsamı</span></div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="mal-classes">'
    '<article class="mal-class is-alert"><b>01 · Parazit görünümü</b><h3>Parasitized</h3>'
    '<p>Yaymada sıtma parazitine ait hücre görünümüyle eşleşen örnekler bu sınıfta değerlendirilir.</p></article>'
    '<article class="mal-class"><b>02 · Sağlıklı görünüm</b><h3>Uninfected</h3>'
    '<p>Parazit görünümü taşımayan, sağlıklı hücrelere daha yakın örnekler bu sınıfta değerlendirilir.</p></article>'
    '</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="mal-note"><b>Yöntem ve sınırlar</b> · Görsel 128 × 128 piksele getirilir ve 0–1 aralığına ölçeklenir. '
    'Uygulama eğitim verisini veya kullanıcı görselini kalıcı olarak saklamaz. Çıktı eğitim ve prototip amaçlı ön taramadır.</div>',
    unsafe_allow_html=True,
)

with st.expander("Teknik ayrıntılar"):
    st.markdown(
        "- Giriş: RGB, 128 × 128 piksel, 0–1 ölçeği\n"
        "- Omurga: ImageNet ağırlıklı VGG16, dondurulmuş özellik çıkarıcı\n"
        "- Çıkış: tek nöronlu sigmoid katmanı\n"
        "- Kodlama: Parasitized = 0, Uninfected = 1\n"
        "- Kullanım: eğitim ve prototip amaçlı ön tarama"
    )
