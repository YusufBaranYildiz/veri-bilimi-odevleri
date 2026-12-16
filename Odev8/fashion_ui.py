"""Shared interface for the fashion recommendation demo."""

from __future__ import annotations

import hashlib
import io
import os
import pickle as pkl
import re
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

MODULE_DIR = Path(__file__).resolve().parent
MODEL_REPO_DEFAULT = "YusufBaranYildiz/moda-butigi-model"
OUTFIT_TARGETS = {
    "Topwear": ["Bottomwear", "Shoes", "Watches"],
    "Bottomwear": ["Topwear", "Shoes", "Belts"],
    "Shoes": ["Topwear", "Bottomwear"],
    "Dress": ["Shoes", "Bags", "Watches"],
    "Eyewear": ["Topwear", "Bottomwear", "Watches"],
    "Watches": ["Topwear", "Bottomwear", "Shoes"],
    "Bags": ["Topwear", "Bottomwear", "Shoes"],
    "Belts": ["Topwear", "Bottomwear", "Shoes"],
    "Wallets": ["Topwear", "Bottomwear", "Shoes"],
    "Sandal": ["Topwear", "Bottomwear"],
    "Flip Flops": ["Topwear", "Bottomwear"],
}
NEUTRAL_COLORS = ["Black", "White", "Grey", "Navy Blue", "Beige", "Brown", "Blue"]


def _data_dir() -> Path:
    return Path(os.getenv("FASHION_DIR", str(MODULE_DIR / "fashion")))


def _styles_csv() -> Path:
    return Path(os.getenv("STYLES_CSV", str(_data_dir() / "styles.csv")))


def _image_dir() -> Path:
    return Path(os.getenv("IMG_DIR", str(_data_dir() / "images")))


@st.cache_resource(show_spinner="Model deposundan indiriliyor")
def _download_asset(repo_id: str, filename: str) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=repo_id, filename=filename)


def _asset_path(env_name: str, filename: str) -> Path:
    configured = os.getenv(env_name, "").strip()
    if configured:
        return Path(configured)
    candidates = (
        MODULE_DIR / filename,
        MODULE_DIR / "bana_her_sey_yakisir" / filename,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    repo_id = os.getenv("FASHION_MODEL_REPO", MODEL_REPO_DEFAULT).strip()
    return Path(_download_asset(repo_id, filename))


def _id_from_path(path) -> int:
    match = re.search(r"(\d+)\.\w+$", str(path))
    if not match:
        raise ValueError("Ürün kimliği okunamadı")
    return int(match.group(1))


def _same_value(series: pd.Series, value):
    return series.isna() if pd.isna(value) else series.eq(value)


def _image_path(product_id: int, path_by_id: dict[int, str] | None = None) -> Path:
    original = path_by_id.get(product_id) if path_by_id else None
    if original and Path(original).is_file():
        return Path(original)
    return _image_dir() / f"{product_id}.jpg"


@st.cache_resource(show_spinner="Stil arşivi hazırlanıyor")
def _load_store():
    csv_path = _styles_csv()
    if not csv_path.is_file():
        raise FileNotFoundError("styles.csv bulunamadı")
    feature_path = _asset_path("FEATURES_PK", "Images_features.pkl")
    filename_path = _asset_path("FILENAMES_PK", "filenames.pkl")
    if not feature_path.is_file() or not filename_path.is_file():
        raise FileNotFoundError("Özellik dosyaları bulunamadı")

    with feature_path.open("rb") as handle:
        features = np.asarray(pkl.load(handle))
    with filename_path.open("rb") as handle:
        filenames = pkl.load(handle)
    if len(features) != len(filenames):
        raise ValueError("Özellik ve dosya sayıları uyuşmuyor")

    import tensorflow as tf
    from sklearn.neighbors import NearestNeighbors
    from tensorflow.keras.applications.resnet50 import ResNet50
    from tensorflow.keras.layers import GlobalMaxPool2D

    backbone = ResNet50(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    backbone.trainable = False
    encoder = tf.keras.Sequential([backbone, GlobalMaxPool2D()])
    neighbors = NearestNeighbors(n_neighbors=6, algorithm="brute", metric="euclidean").fit(features)
    path_by_id = {_id_from_path(path): path for path in filenames}

    frame = pd.read_csv(csv_path, on_bad_lines="skip")
    frame["id"] = pd.to_numeric(frame["id"], errors="coerce")
    frame = frame.dropna(subset=["id"]).copy()
    frame["id"] = frame["id"].astype(int)
    frame["productDisplayName"] = frame["productDisplayName"].fillna("")
    frame = frame[frame["id"].isin(path_by_id)].reset_index(drop=True)
    names = frame.set_index("id")["productDisplayName"].to_dict()
    return encoder, neighbors, filenames, path_by_id, frame, names


def _encode_image(encoder, image: Image.Image) -> np.ndarray:
    from tensorflow.keras.applications.resnet50 import preprocess_input

    image = ImageOps.exif_transpose(image).convert("RGB")
    array = np.asarray(image.resize((224, 224), Image.Resampling.BILINEAR), dtype=np.float32)
    batch = preprocess_input(np.expand_dims(array, 0))
    vector = encoder(batch, training=False).numpy().ravel()
    return vector / (np.linalg.norm(vector) + 1e-8)


def _complete_outfit(query_id: int, frame: pd.DataFrame, count: int = 3) -> dict[str, tuple[list[int], list[str]]]:
    rows = frame.loc[frame["id"] == query_id]
    if rows.empty:
        return {}
    query = rows.iloc[0]
    gender_pool = [query["gender"], "Unisex"]
    candidates = frame[
        frame["gender"].isin(gender_pool)
        & _same_value(frame["usage"], query["usage"])
        & _same_value(frame["season"], query["season"])
    ]
    if candidates.empty:
        candidates = frame[frame["gender"].isin(gender_pool)]

    outfits: dict[str, tuple[list[int], list[str]]] = {}
    for target in OUTFIT_TARGETS.get(query["subCategory"], []):
        pool = candidates[candidates["subCategory"] == target]
        if query["baseColour"] not in NEUTRAL_COLORS and not pool.empty:
            pool = pool[pool["baseColour"].isin(NEUTRAL_COLORS)]
        if not pool.empty:
            sampled = pool.sample(min(count, len(pool)), random_state=0)
            outfits[target] = (
                [int(value) for value in sampled["id"]],
                [str(value) for value in sampled["productDisplayName"]],
            )
    return outfits


def _compute_recommendations(image_bytes: bytes) -> dict:
    encoder, neighbors, filenames, path_by_id, frame, names = _load_store()
    image = Image.open(io.BytesIO(image_bytes))
    image.load()
    image = ImageOps.exif_transpose(image).convert("RGB")
    _, indices = neighbors.kneighbors([_encode_image(encoder, image)])
    near_ids = [_id_from_path(filenames[index]) for index in indices[0][:6]]
    query_id = near_ids[0]
    query_rows = frame.loc[frame["id"] == query_id]
    query_meta = {}
    if not query_rows.empty:
        query_row = query_rows.iloc[0]
        query_meta = {
            "name": str(query_row["productDisplayName"]),
            "subCategory": str(query_row["subCategory"]),
            "baseColour": str(query_row["baseColour"]),
            "usage": str(query_row["usage"]),
            "gender": str(query_row["gender"]),
        }
    return {
        "near_ids": near_ids[:5],
        "near_names": [str(names.get(value, "")) for value in near_ids[:5]],
        "path_by_id": path_by_id,
        "query_meta": query_meta,
        "outfits": _complete_outfit(query_id, frame),
    }


def _scene_uri(filename: str) -> str:
    path = MODULE_DIR / "assets" / filename
    try:
        import base64

        return "data:image/webp;base64," + base64.b64encode(path.read_bytes()).decode("ascii")
    except OSError:
        return ""



def _render_gallery(ids: list[int], captions: list[str], path_by_id: dict[int, str]) -> None:
    if not ids:
        return
    columns = st.columns(len(ids))
    for index, (column, product_id, caption) in enumerate(zip(columns, ids, captions), start=1):
        path = _image_path(product_id, path_by_id)
        if path.is_file():
            column.image(str(path), width="stretch", caption=f"{index:02d} · {caption}")
        else:
            column.markdown(
                '<div class="btq-missing">Görsel bulunamadı</div>',
                unsafe_allow_html=True,
            )


_FASHION_CSS = r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Playfair+Display:ital,wght@0,500;0,600;0,700;0,900;1,500;1,600;1,700&family=Work+Sans:wght@400;500;600&family=Zalando+Sans+Expanded:wght@400;500;600;700&display=swap');
:root {
  --btq-ink:#2a1218; --btq-wine:#641c30; --btq-rose:#b76b79; --btq-ivory:#f1e6da; --btq-paper:#fcf7ee;
  --font-display:"Playfair Display", Georgia, serif;
  --font-body:"Work Sans", system-ui, sans-serif;
  --font-meta:"IBM Plex Mono", monospace;
}
html { scrollbar-width: thin; }
[data-testid="stHeader"] { background: transparent; height: 0; }
[data-testid="stToolbar"], [data-testid="stToolbarActions"], [data-testid="stAppDeployButton"], [data-testid="stStatusWidget"], #MainMenu { display: none !important; }
.stApp { color: var(--btq-ink); background: var(--btq-ivory); font-family: var(--font-body); }
.block-container { max-width: 1280px; padding: 1rem 1.4rem 3rem 1.4rem; }
.stApp p, .stApp li { text-wrap: pretty; }
[data-testid="stCaptionContainer"] { font-family: var(--font-meta); font-size: .68rem; letter-spacing: .02em; }
[data-testid="stAlert"] { border-radius: 0; }
[data-testid="stImage"] img { display: block; max-width: 100%; }
[data-testid="stExpander"] { border-radius: 0 !important; }

/* Vitrin posteri */
.btq-awning { display: flex; justify-content: space-between; align-items: center; gap: 1rem; padding: .62rem .2rem; border-top: 2px solid var(--btq-ink); border-bottom: 1px solid var(--btq-ink); font: 600 .58rem/1.2 "Zalando Sans Expanded", sans-serif; letter-spacing: .17em; text-transform: uppercase; color: var(--btq-wine); }
.btq-awning b { color: var(--btq-ink); }
.btq-house { position: relative; min-height: 468px; margin-top: .8rem; display: grid; grid-template-columns: 1.03fr .97fr; background: linear-gradient(108deg, #f4e8db 0%, #ead8cd 56%, #d9bfb8 100%); overflow: hidden; }
.btq-house-shot { position: absolute; inset: 0 0 0 43%; background-size: cover; background-position: center; clip-path: polygon(15% 0, 100% 0, 100% 100%, 0 100%); }
.btq-house-shot::after { content: ""; position: absolute; inset: 0; background: linear-gradient(90deg, rgba(42,18,24,.34) 0%, rgba(42,18,24,.04) 46%, rgba(42,18,24,.14) 100%); }
.btq-house-copy { position: relative; z-index: 2; align-self: center; padding: 2.5rem .8rem 2.5rem 2.6rem; max-width: 710px; }
.btq-seller { display: inline-flex; align-items: center; gap: .7rem; margin: 0; color: var(--btq-wine); font: 600 .66rem/1 "Zalando Sans Expanded", sans-serif; letter-spacing: .19em; text-transform: uppercase; }
.btq-seller::before { content: ""; width: 38px; height: 1px; background: var(--btq-wine); }
.btq-house h1 { margin: 1rem 0 .95rem; color: var(--btq-ink); font-family: var(--font-display); font-weight: 700; font-size: clamp(4.1rem, 7.9vw, 7rem); line-height: .83; letter-spacing: -.055em; }
.btq-house h1 em { display: block; margin-left: -.035em; color: var(--btq-wine); font-weight: 500; font-style: italic; font-size: 1.07em; line-height: .84; }
.btq-house h1 span { display: block; white-space: nowrap; }
.btq-house-copy p { max-width: 43ch; margin: 0; color: #4e2d35; font-size: .95rem; line-height: 1.65; }
.btq-house-tags { display: flex; flex-wrap: wrap; gap: .4rem .55rem; margin-top: 1.2rem; }
.btq-house-tags span { padding: .32rem .55rem; border: 1px solid rgba(100,28,48,.42); color: var(--btq-wine); font: 600 .57rem/1 var(--font-meta); letter-spacing: .08em; text-transform: uppercase; }
.btq-hanglabel { position: absolute; z-index: 3; right: 2.2rem; top: 2rem; transform: rotate(5deg); padding: .72rem .9rem .68rem 1.45rem; background: var(--btq-paper); border: 1px solid var(--btq-ink); box-shadow: 4px 5px 0 rgba(42,18,24,.25); color: var(--btq-ink); font: 500 .57rem/1.5 var(--font-meta); letter-spacing: .08em; text-transform: uppercase; }
.btq-hanglabel::before { content: ""; position: absolute; left: 9px; top: 50%; width: 7px; height: 7px; margin-top: -3.5px; border: 1px solid var(--btq-ink); border-radius: 50%; background: var(--btq-ivory); }
.btq-hanglabel b { display: block; color: var(--btq-wine); font-weight: 600; }
.btq-edition { position: absolute; z-index: 3; right: .7rem; top: 7.2rem; writing-mode: vertical-rl; color: #fff4e8; font: 500 .58rem/1 var(--font-meta); letter-spacing: .34em; text-transform: uppercase; opacity: .94; }

/* Askı etiketi: yükleme alanı */
.st-key-btq_fitting { position: relative; z-index: 5; width: min(830px, 95%); margin: -46px auto 0; padding: .95rem 1.2rem 1rem; background: var(--btq-paper); border: 1px solid var(--btq-ink); box-shadow: 9px 9px 0 rgba(100,28,48,.17); }
.st-key-btq_fitting::before { content: ""; position: absolute; left: -8px; top: 50%; width: 13px; height: 13px; margin-top: -6.5px; border-radius: 50%; background: var(--btq-ivory); border: 1px solid var(--btq-ink); }
.st-key-btq_fitting [data-testid="stFileUploader"] { margin: 0; }
.st-key-btq_fitting [data-testid="stFileUploaderDropzone"] { min-height: 76px; padding: .55rem .8rem; background: transparent !important; border: 1.5px dashed var(--btq-wine) !important; border-radius: 0 !important; }
.st-key-btq_fitting [data-testid="stFileUploaderDropzone"] button { background: var(--btq-ink) !important; color: #fbf3e7 !important; border: 0 !important; border-radius: 0 !important; font-family: "Zalando Sans Expanded", sans-serif; font-size: .56rem; letter-spacing: .08em; text-transform: uppercase; }
.st-key-btq_fitting [data-testid="stFileUploaderDropzone"] small { color: #64434b; font-family: var(--font-meta); font-size: .65rem; }
.btq-tag-copy span { display: block; margin-bottom: .3rem; color: var(--btq-wine); font: 600 .56rem/1.4 var(--font-meta); letter-spacing: .12em; text-transform: uppercase; }
.btq-tag-copy h2 { margin: 0; color: var(--btq-ink); font: italic 600 1.7rem/1.05 var(--font-display); }

/* Satıcı notu ve sezon şeridi */
.btq-counter { display: grid; grid-template-columns: 1.1fr 1.9fr; gap: 1.6rem; align-items: start; margin: 2rem 0 .2rem; padding-top: 1rem; border-top: 1px solid rgba(42,18,24,.28); }
.btq-counter-lead b { display: block; color: var(--btq-wine); font: italic 600 1.45rem/1.15 var(--font-display); }
.btq-counter-lead span { display: block; margin-top: .25rem; color: #66424a; font: 500 .58rem/1.5 var(--font-meta); letter-spacing: .1em; text-transform: uppercase; }
.btq-steps { list-style: none; display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; margin: 0; padding: 0; }
.btq-steps li { display: grid; grid-template-columns: auto 1fr; gap: .6rem; align-items: baseline; color: #3c1d25; font-size: .86rem; line-height: 1.45; }
.btq-steps li b { color: var(--btq-rose); font: italic 600 1.5rem/1 var(--font-display); }
.btq-leaf { display: flex; flex-wrap: wrap; gap: .4rem 1.5rem; align-items: center; margin-top: 1.35rem; padding: .72rem .1rem; border-top: 1px solid rgba(42,18,24,.22); color: var(--btq-wine); font: 600 .58rem/1.4 "Zalando Sans Expanded", sans-serif; letter-spacing: .14em; text-transform: uppercase; }
.btq-leaf i { width: 4px; height: 4px; background: var(--btq-rose); transform: rotate(45deg); }

/* Tezgâh ve sonuç */
.st-key-btq_result { margin-top: 1.8rem; }
.st-key-btq_result [data-testid="stImage"] img { border: 1px solid rgba(42,18,24,.25); box-shadow: 6px 6px 0 rgba(100,28,48,.13); }
.btq-label { display: flex; justify-content: space-between; align-items: baseline; gap: 1rem; padding-bottom: .48rem; margin-bottom: .6rem; border-bottom: 1px solid var(--btq-ink); }
.btq-label h2 { margin: 0; color: var(--btq-ink); font: italic 600 1.45rem/1 var(--font-display); }
.btq-label span { color: var(--btq-wine); font: 600 .56rem/1.2 var(--font-meta); letter-spacing: .1em; text-transform: uppercase; }
.btq-ticket { padding: 1.25rem 1.35rem; background: var(--btq-ink); color: #f8ecdf; border-top: 6px solid var(--btq-rose); box-shadow: 7px 7px 0 rgba(100,28,48,.18); }
.btq-ticket-head { display: flex; justify-content: space-between; gap: 1rem; padding-bottom: .55rem; border-bottom: 1px solid rgba(248,236,223,.25); color: #e1b6be; font: 600 .58rem/1.3 var(--font-meta); letter-spacing: .11em; text-transform: uppercase; }
.btq-ticket h2 { margin: .85rem 0 .45rem; color: #fff6ea; font: 600 1.95rem/1.08 var(--font-display); }
.btq-ticket p { margin: 0 0 .9rem; color: #d7bfc2; font-size: .86rem; line-height: 1.55; }
.btq-chips { display: flex; flex-wrap: wrap; gap: .4rem; }
.btq-chips span { padding: .34rem .6rem; border: 1px solid rgba(231,186,195,.45); color: #f2d5da; font: 500 .58rem/1 var(--font-meta); letter-spacing: .06em; text-transform: uppercase; }
.btq-collection-head { display: flex; justify-content: space-between; align-items: baseline; gap: 1rem; margin: 1.75rem 0 .55rem; padding-top: .9rem; border-top: 2px solid var(--btq-ink); }
.btq-collection-head h3 { margin: 0; color: var(--btq-ink); font: 700 1.65rem/1 var(--font-display); }
.btq-collection-head span { color: var(--btq-wine); font: 600 .58rem/1 var(--font-meta); letter-spacing: .11em; text-transform: uppercase; }
.btq-subhead { margin: 1rem 0 .45rem; padding-bottom: .3rem; border-bottom: 1px solid rgba(42,18,24,.22); color: var(--btq-wine); font: italic 600 1.25rem/1.1 var(--font-display); }
.btq-callout { padding: 1.05rem 1.15rem; background: var(--btq-paper); border-left: 5px solid var(--btq-wine); color: #4b2830; line-height: 1.6; }
.btq-missing { min-height: 180px; display: grid; place-items: center; padding: 1rem; border: 1px dashed rgba(42,18,24,.35); color: var(--btq-wine); font: 500 .65rem/1.4 var(--font-meta); text-align: center; }
.stApp [data-baseweb="segmented-control"] { border-radius: 0; background: transparent; border: 1px solid rgba(42,18,24,.28); }
.stApp [data-baseweb="segmented-control"] button { border-radius: 0 !important; font: 500 .65rem/1 var(--font-meta); letter-spacing: .06em; text-transform: uppercase; }
[data-testid="stSidebar"] { background: var(--btq-ink); color: #f8eade; }
[data-testid="stSidebar"] h3, [data-testid="stSidebar"] p, [data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: #f3dfdc !important; }

@media (max-width: 900px) {
  .btq-house { grid-template-columns: 1fr; min-height: 0; }
  .btq-house-copy { padding: 2.1rem 1.35rem 2.4rem; }
  .btq-house h1 { font-size: clamp(3.5rem, 13vw, 5.4rem); }
  .btq-house-shot { position: relative; inset: auto; min-height: 250px; clip-path: none; order: 2; grid-column: 1; }
  .btq-hanglabel { top: auto; bottom: 1.1rem; right: 1rem; }
  .btq-edition { display: none; }
  .btq-counter { grid-template-columns: 1fr; gap: 1rem; }
}
@media (max-width: 760px) {
  .block-container { padding: .7rem .75rem 2rem; }
  .btq-awning { font-size: .53rem; letter-spacing: .1em; }
  .btq-awning span:nth-child(3) { display: none; }
  .st-key-btq_fitting { width: 96%; margin-top: -26px; padding: .85rem .85rem .9rem; }
  .btq-steps { grid-template-columns: 1fr; gap: .55rem; }
  .btq-label { flex-direction: column; gap: .2rem; }
}
@media (max-width: 460px) {
  .btq-house h1 { font-size: clamp(2.9rem, 14.5vw, 3.45rem); }
  .btq-house h1 span { white-space: normal; }
  .btq-house-copy { padding: 1.7rem 1rem 2rem; }
  .btq-tag-copy h2 { font-size: 1.45rem; }
}
</style>
"""


def _sidebar_info() -> None:
    with st.sidebar:
        st.markdown("### Stil arşivi")
        st.caption("Ürün önerileri yerel katalogdan üretilir. Yüklenen fotoğraf yalnızca özellik çıkarımı için kullanılır.")
        st.markdown("### Kapsam")
        st.caption("Sonuçlar arşivdeki ürünlerle sınırlıdır. Farklı arka plan ve açılardaki fotoğraflar en yakın ürün grubunu etkileyebilir.")


def _render_counter_note() -> None:
    st.markdown(
        """
<section class="btq-counter">
  <div class="btq-counter-lead">
    <b>Satıcı notu</b>
    <span>Vitrine bir parça bırakın, gerisini birlikte seçelim.</span>
  </div>
  <ol class="btq-steps">
    <li><b>01</b><span>Parçanın net bir fotoğrafını seçin.</span></li>
    <li><b>02</b><span>Arşivdeki en yakın beş parçayı görün.</span></li>
    <li><b>03</b><span>Yanına yakışan tamamlayıcılara bakın.</span></li>
  </ol>
</section>
<div class="btq-leaf"><span>ResNet50 benzerlik</span><i></i><span>5 yakın ürün</span><i></i><span>Kombin önerileri</span><i></i><span>Sezon 01</span></div>
""",
        unsafe_allow_html=True,
    )


def run_fashion_app() -> None:
    st.set_page_config(
        page_title="Moda Butiği · Görsel Stil Danışmanı",
        page_icon=":material/styler:",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(_FASHION_CSS, unsafe_allow_html=True)
    rack_uri = _scene_uri("fashion_rack.webp")
    shot_style = (
        f"background-image:url('{rack_uri}')"
        if rack_uri
        else "background:linear-gradient(150deg,#4a3046,#8a5b45)"
    )
    st.markdown(
        f"""
<div class="btq-awning"><span><b>Moda Butiği</b> · kişisel stil danışmanı</span><span>Vitrin 01</span><span>Görsel arşiv · ResNet50</span><span>Tezgâh açık</span></div>
<section class="btq-house">
  <div class="btq-house-shot" style="{shot_style}" role="img" aria-label="Butikte askıdaki giysiler"></div>
  <div class="btq-house-copy">
    <p class="btq-seller">Satıcı soruyor</p>
    <h1><em>Neye</em><span>bakmışsınız?</span></h1>
    <p>Bir parça fotoğrafı bırakın. Arşivi tarayıp size en yakın parçaları ve yanına yakışan tamamlayıcıları tezgâha çıkarayım.</p>
    <div class="btq-house-tags"><span>ResNet50 benzerlik</span><span>5 yakın ürün</span><span>Kombin önerileri</span></div>
  </div>
  <div class="btq-hanglabel">Askı no. 01<b>Yeni sezon parçası</b></div>
  <div class="btq-edition">Sezon 01 · vitrin</div>
</section>
""",
        unsafe_allow_html=True,
    )
    _sidebar_info()

    with st.container(key="btq_fitting"):
        tag_column, upload_column = st.columns([0.43, 0.57], gap="small")
        with tag_column:
            st.markdown(
                '<div class="btq-tag-copy"><span>Askı no. 01 · JPG / PNG</span><h2>Parçayı askıya bırakın</h2></div>',
                unsafe_allow_html=True,
            )
        with upload_column:
            uploaded = st.file_uploader(
                "Ürün fotoğrafı seçin",
                type=["jpg", "jpeg", "png"],
                label_visibility="collapsed",
                key="fashion_upload",
            )

    if uploaded is None:
        _render_counter_note()
        return

    try:
        image_bytes = uploaded.getvalue()
        image = Image.open(io.BytesIO(image_bytes))
        image.load()
        image = ImageOps.exif_transpose(image).convert("RGB")
    except Exception:
        st.error("Görsel açılamadı. Geçerli bir JPG veya PNG dosyası yükleyin.")
        return

    signature = hashlib.sha256(image_bytes).hexdigest()
    if st.session_state.get("fashion_signature") != signature:
        try:
            with st.spinner("Benzer ürünler taranıyor"):
                result = _compute_recommendations(image_bytes)
            st.session_state["fashion_signature"] = signature
            st.session_state["fashion_result"] = result
        except Exception:
            st.error(
                "Stil arşivi yüklenemedi. Özellik dosyalarının ve ürün kataloğunun erişilebilir olduğunu kontrol edin."
            )
            return
    result = st.session_state.get("fashion_result")
    if not result:
        return

    with st.container(key="btq_result"):
        preview_column, summary_column = st.columns([0.86, 1.14], gap="large")
        with preview_column:
            st.markdown(
                '<div class="btq-label"><h2>Tezgâhtaki parça</h2><span>Sizin fotoğrafınız</span></div>',
                unsafe_allow_html=True,
            )
            st.image(image, width="stretch", alt="Yüklenen ürün fotoğrafı")
            st.caption(f"{uploaded.name} · {image.width} × {image.height} piksel")
        with summary_column:
            st.markdown(
                '<div class="btq-label"><h2>Arşivdeki en yakın eşleşme</h2><span>Satıcının seçimi</span></div>',
                unsafe_allow_html=True,
            )
            meta = result.get("query_meta") or {}
            name = escape(meta.get("name", "Benzer ürün bulundu"))
            chips = "".join(
                f"<span>{escape(str(value))}</span>"
                for value in [meta.get("subCategory"), meta.get("baseColour"), meta.get("usage"), meta.get("gender")]
                if value
            )
            st.markdown(
                f'<article class="btq-ticket"><div class="btq-ticket-head"><b>Ürün fişi</b><span>Moda Butiği · arşiv</span></div>'
                f'<h2>{name}</h2><p>Benzer parçalar görsel özelliklerin yakınlığına göre sıralandı.</p>'
                f'<div class="btq-chips">{chips}</div></article>',
                unsafe_allow_html=True,
            )

        st.markdown(
            '<div class="btq-collection-head"><h3>Askıdaki seçenekler</h3><span>Görünüm · kişisel seçki</span></div>',
            unsafe_allow_html=True,
        )
        view = st.segmented_control(
            "Görünüm",
            ["Benzer ürünler", "Kombin önerileri"],
            default="Benzer ürünler",
            required=True,
            label_visibility="collapsed",
            key="fashion_view",
        )
        view = view or "Benzer ürünler"

        if view == "Benzer ürünler":
            st.caption("Yüklediğiniz fotoğrafa en yakın beş katalog ürünü.")
            _render_gallery(result["near_ids"], result["near_names"], result["path_by_id"])
        else:
            outfits = result.get("outfits") or {}
            if not outfits:
                st.markdown(
                    '<div class="btq-callout"><strong>Bu ürün için tamamlayıcı bulunamadı.</strong><br>Arşivde uygun kategori veya sezon eşleşmesi yok. Benzer ürünler görünümünden diğer parçalara bakabilirsiniz.</div>',
                    unsafe_allow_html=True,
                )
            else:
                for category, (ids, names) in outfits.items():
                    st.markdown(f'<div class="btq-subhead">{escape(category)} · tamamlayıcılar</div>', unsafe_allow_html=True)
                    _render_gallery(ids, names, result["path_by_id"])
