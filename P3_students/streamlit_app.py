import base64
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from PIL import Image
from scipy import stats
import streamlit as st

# ==============================================================================
# PAGE CONFIG & THEME (MATCHING R SHINY BSLIB CHIPMUNK THEME)
# ==============================================================================
st.set_page_config(
    page_title="Chipmunk",
    page_icon="🐿️",
    layout="wide",
    initial_sidebar_state="expanded",
)

D2_Q_ICON = (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAYAAACqaXHeAAAIsUlEQVR42uWbfbBVVRnGf/vcc/kQVFQQCRig68clQS+IYqMTRmFhNklDWn7UZFmOVpAfqCk3jNBx0mpGSWtISxv1jyT7MK3UUccZykpKTITQFBBBPhUK4d57jn+cZ819WJ19u/ey9+nOcc/s4fDuvdd617PWej+ed92Enl8F3e0mGwQ0A+OBJmAEcJCe/Rt4A3gZeAF4Edhu3zYAZaBEH78SKRuuIcA5wD3AamCPBtLV3Q68CiwFviigHIikrw7eBz4GuAlYlzLIXcBrwBrgn3rvzZR3twA/Aiak9NUnrqL+PQBYAGyNBrEeuB+4BDgJGFqljSFAC/B54C6B4238B7gNOLyvgRAUORV4LlL6ceA8YGD0zRHAZOA04IPAFGBUlbbPBB4E2qzNtcAnzdYkfWG/fxXYa0r+CTjD3h0FXKrBrJHRi5f6bu39R4CrZDDD9X7g4ej9G02P5P85+O+YUm8D19p7U4H7utjfXd27gd8CH7H2vhBtr/u0/Wq+EsKe/74ps05LGmAYcGe0dMvAKnmEK4BPAacDM7Sk5wBLtI1K0Xe/BI5W28cCf7dnSwVAzTxEGPy10cCOlPwMLWU3XncDH5aR7E4MMVUGb5u1s10GEuBQ4El7tiTSLXeD93Hr/F/AWMkvATqimWupAmCjfh8JHKffjVUs+1gNzlfDDXp2EPBHk8/J2zuE6O4IRW0l4C1gkp7PjWb94uj7cTbYBBgN7BBgJ0ZWvRDN5lnqM7T/Xcnfo9VWkhE+3trJbfbvNUU+J9k5JtsKTLPvhgI3azmXgJkGyC59MzVl9hyI5ig2uEryaWZrltlE5ebrgwK/MMV2anA7bTDIx8cBzZn2/CjbIkk37M5YxQGhrQ9JfrPJLsjDHgREH7WBjpPSboxm2TfnRl7gMVM49t1JD4zvFLnIEvAScKDswVptp1VA/zzig8lm4G6T7Hwb4OIoggvyPcDXUgbb0+XaWMXeLJBsjslm57EKbrUApUmNrxQo64GDNZhxMm7h3Zm2jRoyCsAS4C/qeytwGDAYeF0r4+GsjeFAZW0lhaqxK/y6vfuQyT8tWb8c4hDv/3LJbrdsc1SWIEyz5f9lyX4uQDbL0ifAdFPqzmjZZh2KF4HnpcOfJZ+elzFsVaN7tcQHABslu8feWyqFdojIyMUl2aAWmJ0ZK+MX9PphVgAUgBP0+1VFfi3AcMn+oBkZIbeXAA9oPyY50Vhl67usLfYBAfGCngUCpSMLAEKc/7L+DdFfuyUmJ4rUCCshz8QkgLpSRhCLJ1ZZCn6AdEv2F4DAwqy3KA51vsGyNGSAPFsjxxWw3XQaY6s0MEyH9CDO6BKAQdYhRmm9qaAIYKRWxGablXKOq6BgoTc22G3muQZl1VEwJHsjy95me6xR73VoL9aKoGiLdNpbRe/9trht6qC/ZHvMvxeMHBksA1iSvBY8fv9o4P3N+LVnBcAuGZTDJNti+2yQAFkpAjQ2VHkawsR02hZtz93SO5MtsMksK0pCUOejDagswt3uBkJhsKPMQyVGzmw3UMr7C8Bq/W5SJ39VowVlZ4ktu44aABCIkwmixwCelU6BTV4rkjbJAoAQao4WObmCSmUHJTt5ury0FVAGPmrL/Sltx/GSPZclRXay5faBe/uZ/h/C3iQvKqrK4BMZuzWyBU8bIRsm4+wsc4F+wD/U2ZNVEo9v1oqVtT7Otf5DgvZTOhnk4VkEQX7dZAnRRLMFJXmF4TkmPzEf0M+4iA1ihQ5VUFRSKJ45QzzetsHdVXLye3NMf2NGaKH1O1ey+SabmTUAoaEH6SyBTZTsV9bxRTmCENqcoQCnDPxNtmAYFdq8A1ieR5UoNNhinT9uscEmydqAj5nCScaDn2T0+ttywQA/tkn4RF4FktDgYuvsMpuVNuMBZ6ecGOmNCw7fnxIVRy6ks2gSZI/kWR0Kbu5gkSKhGjNdz88z2qwEXG+K9KR4mVSJKC9m35L61XTWJEK1eCfw3og4Ja9VcIpthS1GRsyWImWr1MxIyS6r3bEHmQL8xtrrsDhkpMiPQIlV4wALefrhi0yx16kcfQlKL4+qQb/XChnejfaHaB8/EB2qesUOXYxTNBoOVT1m8UpidcPcQbjGFNxh0VcjsEgBiQOxWTze9zSTn9XMfYXKQYuHxPCUo0MXd1jWNy0qj4UVMN/0u1+Z4Lw8A7TQ6OWRMrcqMEGZ2S3ReYHu3m9Qoda9vD5fgIR37lIW6PWJVvNIZeAbtQDh7Gi211A5zuKkxVnAD6jU9DdQKaF3mEvbpIzuJ1RKbofY97MsAw0zHooxE80Np93X1AKEZu1F73gFcKVxBm5MRyizPEaxRFw9GqoYf1nU5nIZYa84NWkCwkGtTcBnZJtiz1HM+5Dkl0SYuNI7gSdkF2Ypjx9GpcAyQHF8M5WiaivwuypnDTdqJgfYQIJ7Xaj4I9iik+mkyjfy32cKinmSFChWmFPFG8SgbNH9VnS0xu/VAiU+Mhus+xKLPVbb4AM3eHy0Reblnbk2RL9PkyF8xqrGXd2hrnC7wuqBKWeFAwDLLEa4I9oaxSxA6E1EFaKxmJUdqf06RjHBYGN0Nsu9vWTnftzOdESsU6gLNFE5uDHG0var9U27/duieGSY3psn11vMij3uCohiL43r/wppC3ba7BWb4UXRDBfNJng+cWUNiZx9coK0ULihF6c+iykgfLubIFxRaxDydMVHRUFXGgiTtOXiAxZ1CcLCdyMIR0f5wrdSQJgcgXBZPYFwTATC9SkgnKBYJD7vVDcgrOsFCHPrCYTmCIQFKSBMqXcQ1ndRyHEQPAe5lDq4ilbXcBBaU0A4KQLh9HoD4bVugDDV8pZl1MkVBve+CIT59jyxRGqxJWfUIwgbDITrLFQPafQtdP7xB/UIwrERCK32znEiUkpKzalXECZEjNEzwK9F0MTnDKjnlfBiFWKmxL5/A1mXV4Md9lpEhbFeQaUoE/5gs/AOpDk3buQ2wlYAAAAASUVORK5CYII="
)

st.markdown(
    """
    <style>
    .stApp { background-color: #F8F4EF; }
    section[data-testid="stSidebar"] { background-color: #FFFFFF; }

    /* Cards & containers */
    .r-card {
        background: #FFFFFF; border-radius: 14px;
        box-shadow: 0 2px 10px rgba(92, 58, 33, 0.08);
        padding: 18px 22px; margin-bottom: 16px;
    }
    .r-card-header {
        font-weight: 700; font-size: 1.08rem; color: #2C3E50;
        border-bottom: 1px solid #EADFD3; border-left: 5px solid #8B5E3C;
        padding: 4px 0 8px 12px; margin: -4px 0 14px -8px;
    }
    .shoe-caption { color: #576574; font-size: 0.92rem; }

    /* Explain PCA blocks */
    .xp-question {
        color: #576574; font-size: 0.85rem; font-weight: 700;
        text-transform: uppercase; letter-spacing: 0.05em; margin: 4px 0 2px;
    }
    .xp-answer {
        background: #F3EAE0; border-left: 6px solid #8B5E3C; border-radius: 10px;
        padding: 14px 18px; margin: 6px 0 18px; font-size: 1.12rem; font-weight: 650; color: #4A3222;
    }
    .xp-reading {
        background: #FBF8F4; border: 1px solid #E5D8CA; border-radius: 10px;
        padding: 12px 16px; margin: 8px 0 18px; color: #2C3E50;
    }
    .xp-learned {
        background: #FAF1E4; border-left: 6px solid #C9A27E; border-radius: 10px;
        padding: 14px 18px; margin-top: 10px; font-size: 1.03rem; color: #4A3222;
    }
    .xp-label {
        display: block; font-size: 0.78rem; font-weight: 700;
        text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 6px;
    }
    .xp-reading .xp-label { color: #7A5C45; }
    .xp-learned .xp-label { color: #8B5E3C; }
    .xp-reading ul, .xp-learned ul { margin-bottom: 0; padding-left: 1.2rem; }

    /* Method grid */
    .d1-method-grid {
        display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
        gap: 12px; margin-top: 14px;
    }
    .d1-method-grid > div {
        padding: 12px 14px; background: #FBF8F4; border-radius: 8px;
        border-left: 4px solid #8B5E3C; font-size: 0.93rem;
    }

    /* Data 1 & Data 2 headers and question boxes */
    .d2-title { font-size: 1.85rem; font-weight: 800; color: #4A3222; line-height: 1.25; margin: 2px 0 6px; }
    .d2-subtitle { font-size: 1.02rem; color: #576574; margin-bottom: 4px; }
    .d2-question {
        display: flex; align-items: center; gap: 12px;
        font-size: 1.22rem; font-weight: 750; color: #1F2D3A; background: #FFFFFF;
        border: 2px solid #1F2D3A; border-radius: 12px; padding: 12px 18px; margin: 4px 0 18px;
    }
    .d2-q-icon { width: 28px; height: 28px; flex-shrink: 0; }
    .d2-why {
        background: #FBF8F4; border-left: 4px solid #7A5C45; border-radius: 8px;
        padding: 10px 14px; margin: 6px 0 12px; color: #4A3222;
    }
    .d2-why b { color: #7A5C45; }

    /* Badges */
    .cat-badge {
        display: inline-block; padding: 2px 10px; border-radius: 999px;
        color: #FFFFFF; font-size: 0.85rem; font-weight: 600; margin-right: 4px;
    }
    .pca-swatch {
        display: inline-block; width: 14px; height: 14px; margin-right: 6px;
        border: 1px solid #b8c4cc; border-radius: 3px; vertical-align: -2px;
    }
    .styled-table {
        width: 100%; border-collapse: collapse; margin: 8px 0 14px; font-size: 0.93rem;
    }
    .styled-table th {
        background-color: #F3EAE0; color: #4A3222; text-align: left;
        padding: 8px 10px; border-bottom: 2px solid #D5C4B3;
    }
    .styled-table td {
        padding: 7px 10px; border-bottom: 1px solid #EADFD3; vertical-align: top;
    }
    .styled-table tr:nth-child(even) { background-color: #FBF8F4; }

    /* Pill-like tabs */
    button[data-baseweb="tab"] {
        border-radius: 999px !important;
        padding: 6px 16px !important;
        font-weight: 600 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def xp_question(text: str):
    st.markdown(f'<div class="xp-question">{text}</div>', unsafe_allow_html=True)


def xp_answer(text: str):
    st.markdown(f'<div class="xp-answer">{text}</div>', unsafe_allow_html=True)


def xp_reading(items_html: str):
    st.markdown(
        f'<div class="xp-reading"><span class="xp-label">What this graph shows</span>{items_html}</div>',
        unsafe_allow_html=True,
    )


def xp_learned(text_html: str):
    st.markdown(
        f'<div class="xp-learned"><span class="xp-label">What we learned</span>{text_html}</div>',
        unsafe_allow_html=True,
    )


def d2_question(text: str):
    st.markdown(
        f'<div class="d2-question"><img src="{D2_Q_ICON}" class="d2-q-icon" alt=""/><span>Q. {text}</span></div>',
        unsafe_allow_html=True,
    )


def d2_why(html_text: str):
    st.markdown(f'<div class="d2-why">{html_text}</div>', unsafe_allow_html=True)


# ==============================================================================
# CONSTANTS & PATHS (EXACT SAME LAYER AS app.R)
# ==============================================================================
IMAGE_SIDE = 64
PIXEL_COUNT = IMAGE_SIDE * IMAGE_SIDE
NEIGHBORS = 5
MAX_PCS = 100

DATA_DIR = Path("data")
CATALOGUE_DIR = DATA_DIR / "shoes"
CATALOGUE_CSV = DATA_DIR / "shoes_meta.csv"
CACHE_DIR = Path("generated") / "cache"
PY_PCA_CACHE = CACHE_DIR / "pca_cache_py.npz"
PY_LOO_CACHE = CACHE_DIR / "loo_cache_py.npz"
PY_METHODS_CACHE = CACHE_DIR / "methods_cache_py.npz"
ROUTES_FILE = DATA_DIR / "incheon_routes_monthly.csv"
D1_DIR = Path("pre_final_final")
D1_PY_DIR = D1_DIR / "cache" / "results_py"

CACHE_DIR.mkdir(parents=True, exist_ok=True)

DARK3_PALETTE = ["#E16A86", "#909800", "#00AD9A", "#9183E6", "#D87700", "#00A3D3"]


def cat_badge(cat: str, color_map: dict) -> str:
    return f'<span class="cat-badge" style="background:{color_map[cat]};">{cat}</span>'


# ==============================================================================
# 1. PCA BACKEND (MATCHING R EXACTLY)
# ==============================================================================
def read_png_vector(path: Path) -> np.ndarray:
    img = Image.open(path)
    arr = np.asarray(img, dtype=np.float64) / 255.0
    if arr.ndim == 3:
        if arr.shape[2] >= 3:
            gray = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
        else:
            gray = arr[:, :, 0]
    else:
        gray = arr
    return np.round(np.clip(gray, 0.0, 1.0) * 255.0).flatten(order="F")


def image_to_vector(uploaded_file, flip: bool = False) -> np.ndarray:
    img = Image.open(uploaded_file)
    arr = np.asarray(img, dtype=np.float64) / 255.0
    if arr.ndim == 2:
        arr = arr[:, :, None]
    ch = arr.shape[2]
    if ch >= 3:
        gray = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    else:
        gray = arr[:, :, 0]
    if ch in (2, 4):
        alpha = arr[:, :, ch - 1]
        gray = gray * alpha + (1.0 - alpha)

    h, w = gray.shape
    side = max(h, w)
    sq = np.ones((side, side), dtype=np.float64)
    r0 = (side - h) // 2
    c0 = (side - w) // 2
    sq[r0 : r0 + h, c0 : c0 + w] = gray

    if side >= IMAGE_SIDE:
        grp = np.ceil(np.arange(1, side + 1) * IMAGE_SIDE / side).astype(int) - 1
        small = np.zeros((IMAGE_SIDE, IMAGE_SIDE), dtype=np.float64)
        temp = np.zeros((IMAGE_SIDE, side), dtype=np.float64)
        for i in range(IMAGE_SIDE):
            mask = grp == i
            if np.any(mask):
                temp[i, :] = sq[mask, :].mean(axis=0)
        for j in range(IMAGE_SIDE):
            mask = grp == j
            if np.any(mask):
                small[:, j] = temp[:, mask].mean(axis=1)
    else:
        idx = np.ceil(np.arange(1, IMAGE_SIDE + 1) * side / IMAGE_SIDE).astype(int) - 1
        small = sq[np.ix_(idx, idx)]

    if flip:
        small = small[:, ::-1]
    return np.round(np.clip(small, 0.0, 1.0) * 255.0).flatten(order="F")


def predict_category_r_tiebreak(categories: list[str]) -> str:
    counts = {}
    for c in categories:
        counts[c] = counts.get(c, 0) + 1
    max_v = max(counts.values())
    tied = {c for c, v in counts.items() if v == max_v}
    for c in categories:
        if c in tied:
            return c
    return categories[0]


@st.cache_resource(show_spinner="Loading Shoe Catalogue & Computing PCA...")
def load_pca_bundle():
    shoes_meta = pd.read_csv(CATALOGUE_CSV)
    shoes_meta["id"] = shoes_meta["id"].astype(int)
    shoes_meta["category"] = shoes_meta["category"].astype(str).str.strip()
    category_levels = sorted(shoes_meta["category"].unique().tolist())
    category_colors = {
        cat: DARK3_PALETTE[i % len(DARK3_PALETTE)] for i, cat in enumerate(category_levels)
    }

    if PY_PCA_CACHE.exists():
        npz = np.load(PY_PCA_CACHE)
        X = npz["X"]
        x_bar = npz["x_bar"]
        loadings = npz["loadings"]
        scores = npz["scores"]
        var_explained = npz["var_explained"]
    else:
        paths = [CATALOGUE_DIR / f"{i:04d}.png" for i in shoes_meta["id"]]
        X = np.vstack([read_png_vector(p) for p in paths])
        x_bar = X.mean(axis=0)
        centered = X - x_bar
        n_pcs = min(MAX_PCS, X.shape[0] - 1, X.shape[1])
        _, s, vt = np.linalg.svd(centered, full_matrices=False)
        loadings = vt[:n_pcs, :].T
        scores = centered @ loadings
        var_explained = 100.0 * (s[:n_pcs] ** 2) / np.sum(s**2)
        np.savez_compressed(
            PY_PCA_CACHE,
            X=X,
            x_bar=x_bar,
            loadings=loadings,
            scores=scores,
            var_explained=var_explained,
        )

    k_max = loadings.shape[1]
    cats_arr = shoes_meta["category"].to_numpy(dtype=str)

    if PY_LOO_CACHE.exists():
        loo_npz = np.load(PY_LOO_CACHE)
        loo_overall = loo_npz["overall"]
        loo_by_cat = loo_npz["by_cat"]
    else:
        n = scores.shape[0]
        d2 = np.zeros((n, n), dtype=np.float64)
        loo_overall = np.zeros(k_max, dtype=np.float64)
        loo_by_cat = np.zeros((k_max, len(category_levels)), dtype=np.float64)
        for k in range(k_max):
            diff_k = scores[:, k : k + 1] - scores[:, k : k + 1].T
            d2 += diff_k**2
            np.fill_diagonal(d2, np.inf)
            preds = []
            for i in range(n):
                nbrs = np.argsort(d2[i])[:NEIGHBORS]
                preds.append(predict_category_r_tiebreak(cats_arr[nbrs].tolist()))
            preds = np.array(preds)
            correct = preds == cats_arr
            loo_overall[k] = correct.mean()
            for j, cn in enumerate(category_levels):
                loo_by_cat[k, j] = correct[cats_arr == cn].mean()
        np.savez_compressed(PY_LOO_CACHE, overall=loo_overall, by_cat=loo_by_cat)

    loo_best_k = int(np.argmax(loo_overall)) + 1

    disc_pcs = min(10, k_max)
    pc_t_stats = np.zeros((disc_pcs, len(category_levels)), dtype=np.float64)
    for j, cn in enumerate(category_levels):
        is_cat = cats_arr == cn
        for p_idx in range(disc_pcs):
            t_res = stats.ttest_ind(
                scores[is_cat, p_idx], scores[~is_cat, p_idx], equal_var=False
            )
            pc_t_stats[p_idx, j] = abs(t_res.statistic)
    best_t_pcs = np.argsort(-pc_t_stats, axis=0)[:2, :]

    method_names = [
        "Current: 5 nearest shoes",
        "3 nearest shoes",
        "9 nearest shoes",
        "Closer shoes count more (9 shoes)",
        "Standardized PCs",
        "Standardized + 5-check",
        "One-vs-rest (2 PCs per category)",
    ]
    method_groups = {
        "Current: 5 nearest shoes": "Current method",
        "3 nearest shoes": "Change the vote",
        "9 nearest shoes": "Change the vote",
        "Closer shoes count more (9 shoes)": "Change the vote",
        "Standardized PCs": "Listen to the small PCs",
        "Standardized + 5-check": "Listen to the small PCs",
        "One-vs-rest (2 PCs per category)": "Use only each category's best PCs",
    }

    if PY_METHODS_CACHE.exists():
        m_npz = np.load(PY_METHODS_CACHE)
        if int(m_npz["best_k"]) == loo_best_k:
            methods_acc = m_npz["acc"]
        else:
            methods_acc = None
    else:
        methods_acc = None

    if methods_acc is None:
        S = scores[:, :loo_best_k]
        n = S.shape[0]

        def sq_dist(mat):
            sq = np.sum(mat**2, axis=1, keepdims=True)
            D = sq + sq.T - 2.0 * (mat @ mat.T)
            np.fill_diagonal(D, np.inf)
            return D

        def knn_vote(D, k=NEIGHBORS, weighted=False):
            out = []
            for i in range(n):
                nb = np.argsort(D[i])[:k]
                if not weighted:
                    out.append(predict_category_r_tiebreak(cats_arr[nb].tolist()))
                else:
                    w = 1.0 / np.sqrt(np.maximum(D[i, nb], 1e-9))
                    w_sum = {}
                    for weight, lbl in zip(w, cats_arr[nb]):
                        w_sum[lbl] = w_sum.get(lbl, 0.0) + weight
                    out.append(max(w_sum.items(), key=lambda kv: kv[1])[0])
            return np.array(out)

        D_raw = sq_dist(S)
        Z = S / S.std(axis=0, ddof=1, keepdims=True)
        preds_dict = {
            "Current: 5 nearest shoes": knn_vote(D_raw, 5, False),
            "3 nearest shoes": knn_vote(D_raw, 3, False),
            "9 nearest shoes": knn_vote(D_raw, 9, False),
            "Closer shoes count more (9 shoes)": knn_vote(D_raw, 9, True),
            "Standardized PCs": knn_vote(sq_dist(Z), 5, False),
        }

        runs_D = {}
        runs_nb = {}
        for j, cn in enumerate(category_levels):
            w = np.ones(loo_best_k)
            top = best_t_pcs[:, j]
            w[top[top < loo_best_k]] = 3.0
            D_c = sq_dist(Z * np.sqrt(w))
            runs_D[cn] = D_c
            runs_nb[cn] = np.argsort(D_c, axis=1)[:, :NEIGHBORS]

        cur_pred = preds_dict["Current: 5 nearest shoes"]
        p_5check = []
        for i in range(n):
            votes = {
                cn: int(np.sum(cats_arr[runs_nb[cn][i]] == cn)) for cn in category_levels
            }
            mx = max(votes.values())
            tied = [cn for cn, v in votes.items() if v == mx]
            if len(tied) == 1:
                p_5check.append(tied[0])
            elif cur_pred[i] in tied:
                p_5check.append(cur_pred[i])
            else:
                best_tie = min(
                    tied, key=lambda cn: np.min(runs_D[cn][i, cats_arr == cn])
                )
                p_5check.append(best_tie)
        preds_dict["Standardized + 5-check"] = np.array(p_5check)

        share_mat = np.zeros((n, len(category_levels)))
        for j, cn in enumerate(category_levels):
            top = best_t_pcs[:, j]
            D_ovr = sq_dist(Z[:, top[top < loo_best_k]])
            nb = np.argsort(D_ovr, axis=1)[:, :NEIGHBORS]
            share_mat[:, j] = np.mean(cats_arr[nb] == cn, axis=1)
        preds_dict["One-vs-rest (2 PCs per category)"] = np.array(
            [category_levels[idx] for idx in np.argmax(share_mat, axis=1)]
        )

        methods_acc = np.zeros((len(method_names), 1 + len(category_levels)))
        for r_idx, m_name in enumerate(method_names):
            p = preds_dict[m_name]
            methods_acc[r_idx, 0] = np.mean(p == cats_arr)
            for j, cn in enumerate(category_levels):
                methods_acc[r_idx, j + 1] = np.mean(p[cats_arr == cn] == cn)
        np.savez_compressed(PY_METHODS_CACHE, best_k=loo_best_k, acc=methods_acc)

    xc = X - x_bar
    xc_sq = np.sum(xc**2, axis=1, keepdims=True)
    cum_scores_sq = np.cumsum(scores**2, axis=1)
    lost_share = np.sqrt(np.maximum(0.0, 1.0 - cum_scores_sq / xc_sq))
    lost_by_cat = {
        cn: lost_share[cats_arr == cn].mean(axis=0) for cn in category_levels
    }

    cat_diff = {
        cn: X[cats_arr == cn].mean(axis=0) - x_bar for cn in category_levels
    }

    # Most alike category pair (pixel correlation of cat_diff)
    best_pair = None
    best_r = -2.0
    for i in range(len(category_levels)):
        for j in range(i + 1, len(category_levels)):
            c1, c2 = category_levels[i], category_levels[j]
            r_val = float(np.corrcoef(cat_diff[c1], cat_diff[c2])[0, 1])
            if r_val > best_r:
                best_r = r_val
                best_pair = (c1, c2)

    return {
        "meta": shoes_meta,
        "category_levels": category_levels,
        "category_colors": category_colors,
        "X": X,
        "x_bar": x_bar,
        "loadings": loadings,
        "scores": scores,
        "var_explained": var_explained,
        "k_max": k_max,
        "loo_overall": loo_overall,
        "loo_by_cat": loo_by_cat,
        "loo_best_k": loo_best_k,
        "pc_t_stats": pc_t_stats,
        "best_t_pcs": best_t_pcs,
        "method_names": method_names,
        "method_groups": method_groups,
        "methods_acc": methods_acc,
        "lost_share": lost_share,
        "lost_by_cat": lost_by_cat,
        "cat_diff": cat_diff,
        "most_alike": {"pair": best_pair, "r": best_r},
    }


def find_similar_shoes(pca: dict, query_vec: np.ndarray, K: int, exclude_id: int | None = None):
    V = pca["loadings"][:, :K]
    q_scores = (query_vec - pca["x_bar"]) @ V
    cat_scores = pca["scores"][:, :K]
    d2 = np.sum((cat_scores - q_scores) ** 2, axis=1)
    if exclude_id is not None:
        matches = np.where(pca["meta"]["id"].values == int(exclude_id))[0]
        if len(matches) > 0:
            d2[matches[0]] = np.inf
    nearest = np.argsort(d2)[:NEIGHBORS]
    top5 = pd.DataFrame(
        {
            "Rank": np.arange(1, NEIGHBORS + 1),
            "ID": pca["meta"]["id"].values[nearest],
            "Category": pca["meta"]["category"].values[nearest],
            "Distance": np.round(np.sqrt(d2[nearest]), 2),
        }
    )
    pred = predict_category_r_tiebreak(top5["Category"].tolist())
    return {
        "best_id": int(top5["ID"].iloc[0]),
        "top5": top5,
        "prediction": pred,
        "query_scores": q_scores,
    }


def reconstruct_shoe(pca: dict, vec: np.ndarray, K: int) -> np.ndarray:
    V = pca["loadings"][:, :K]
    q = (vec - pca["x_bar"]) @ V
    return pca["x_bar"] + V @ q


def detail_lost_single(pca: dict, vec: np.ndarray, K: int) -> float:
    xc = vec - pca["x_bar"]
    s = pca["loadings"][:, :K].T @ xc
    return float(np.sqrt(max(0.0, 1.0 - np.sum(s**2) / np.sum(xc**2))))


def render_shoe_fig(
    vec: np.ndarray,
    title: str = "",
    signed: bool = False,
    bottom: str = "",
    bound: float | None = None,
    title_col: str = "black",
):
    mat = vec.reshape((IMAGE_SIDE, IMAGE_SIDE), order="F")
    fig, ax = plt.subplots(figsize=(2.6, 2.8), dpi=120)
    if signed:
        if bound is None:
            bound = float(np.max(np.abs(vec)))
        if not np.isfinite(bound) or bound == 0:
            bound = 1.0
        ax.imshow(mat, cmap="RdBu_r", vmin=-bound, vmax=bound, aspect="equal")
    else:
        ax.imshow(mat, cmap="gray", vmin=0, vmax=255, aspect="equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title, fontsize=9.5, pad=6, color=title_col, fontweight="bold")
    if bottom:
        ax.set_xlabel(bottom, fontsize=8.5, labelpad=4)
    fig.tight_layout(pad=0.3)
    return fig


# ==============================================================================
# 2. DATA 1 LOADER (PRE-EXPORTED JSON/CSV FROM pre_final_final)
# ==============================================================================
@st.cache_data(show_spinner="Loading Data 1 (K-pop & Billboard Lyrics)...")
def load_data1_bundle():
    if not (D1_PY_DIR / "meta.json").exists():
        return None
    with open(D1_PY_DIR / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    out = {
        "meta": meta,
        "songs_B": pd.read_csv(D1_PY_DIR / "songs_B.csv"),
        "songs_M": pd.read_csv(D1_PY_DIR / "songs_M.csv"),
        "enM": pd.read_csv(D1_PY_DIR / "songs_enM.csv").values,
        "koM": pd.read_csv(D1_PY_DIR / "songs_koM.csv").values,
        "sc_songs": pd.read_csv(D1_PY_DIR / "sc_songs.csv") if (D1_PY_DIR / "sc_songs.csv").exists() else None,
        "dict": pd.read_csv(D1_PY_DIR / "dict.csv"),
        "kpop_trend": pd.read_csv(D1_PY_DIR / "kpop_trend.csv"),
        "conv_tab": pd.read_csv(D1_PY_DIR / "conv_tab.csv"),
        "moved_tab": pd.read_csv(D1_PY_DIR / "moved_tab.csv"),
        "cf": pd.read_csv(D1_PY_DIR / "cf.csv"),
        "cfemo": pd.read_csv(D1_PY_DIR / "cfemo.csv"),
        "engbuck": pd.read_csv(D1_PY_DIR / "engbuck.csv"),
        "link_cov": pd.read_csv(D1_PY_DIR / "link_cov.csv"),
        "link_eng": pd.read_csv(D1_PY_DIR / "link_eng.csv"),
        "engemo_prof": pd.read_csv(D1_PY_DIR / "engemo_prof.csv", index_col=0),
        "bucket_prof": pd.read_csv(D1_PY_DIR / "bucket_prof.csv", index_col=0),
    }
    return out


# ==============================================================================
# 3. DATA 2 LOADER (INCHEON AIRPORT ROUTES)
# ==============================================================================
D2_CARRIERS = ["Korean LCC", "Korean full-service", "Foreign airlines"]
D2_CARRIER_COLORS = {
    "Korean LCC": "#E76F51",
    "Korean full-service": "#264653",
    "Foreign airlines": "#A8B5BF",
}
D2_REGIONS = ["Americas", "Europe", "China", "Japan", "Southeast Asia", "Northeast Asia"]
D2_NORMAL_YEARS = [2018, 2019, 2024, 2025]
D2_SHARE_YEARS = [2018, 2019, 2023, 2024, 2025]
MONTH_ABB = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def days_in_month(year: int, month: int) -> int:
    base = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][month - 1]
    return base + (1 if (month == 2 and year % 4 == 0) else 0)


def format_month_ranges(months: list[int]) -> str:
    if not months:
        return "none"
    if len(months) == 12:
        return "all year"
    in_set = set(months)
    starts = [m for m in range(1, 13) if (m in in_set) and (((m - 2) % 12 + 1) not in in_set)]
    parts = []
    for st_m in starts:
        en_m = st_m
        while ((en_m % 12) + 1) in in_set and ((en_m % 12) + 1) != st_m:
            en_m = (en_m % 12) + 1
        if en_m == st_m:
            parts.append(MONTH_ABB[st_m - 1])
        else:
            parts.append(f"{MONTH_ABB[st_m - 1]}–{MONTH_ABB[en_m - 1]}")
    return ", ".join(parts)


def ols_slope_log(df: pd.DataFrame) -> tuple[float, float]:
    x = np.log(df["pax_idx"].values)
    y = np.log(df["fl_idx"].values)
    b, a = np.polyfit(x, y, 1)
    return float(a), float(b)


@st.cache_data(show_spinner="Loading Data 2 (Incheon Airport Routes)...")
def load_data2_bundle():
    routes = pd.read_csv(ROUTES_FILE, encoding="utf-8")
    routes["carrier"] = np.where(
        routes["airline_group"].isin(D2_CARRIERS[:2]),
        routes["airline_group"],
        "Foreign airlines",
    )

    sub1 = routes[
        routes["year"].isin(D2_NORMAL_YEARS)
        & routes["region"].isin(D2_REGIONS)
        & ~((routes["region"] == "Japan") & (routes["year"] == 2019))
    ].copy()
    d2_demand = sub1.groupby(["region", "year", "month"], as_index=False)["passengers"].sum()
    d2_demand["days"] = [days_in_month(y, m) for y, m in zip(d2_demand["year"], d2_demand["month"])]
    d2_demand["p"] = d2_demand["passengers"] / d2_demand["days"]
    d2_demand["idx"] = d2_demand["p"] / d2_demand.groupby(["region", "year"])["p"].transform("mean")

    d2_demand_avg = (
        d2_demand.groupby(["region", "month"], as_index=False)
        .agg(idx=("idx", "mean"), lo=("idx", "min"), hi=("idx", "max"))
    )

    season_rows = []
    for r in D2_REGIONS:
        w = (
            d2_demand[d2_demand["region"] == r]
            .pivot(index="month", columns="year", values="idx")
            .sort_index()
        )
        cm = np.corrcoef(w.values.T)
        iu = np.triu_indices_from(cm, k=1)
        rep_r = float(np.mean(cm[iu]))
        a = d2_demand_avg[d2_demand_avg["region"] == r].sort_values("month")
        idx_vals = a["idx"].values
        months_vals = a["month"].values
        busy_m = [int(m) for m, v in zip(months_vals, idx_vals) if v >= 1.10]
        quiet_m = [int(m) for m, v in zip(months_vals, idx_vals) if v <= 0.90]
        season_rows.append(
            {
                "region": r,
                "ratio": float(idx_vals.max() / idx_vals.min()),
                "r": rep_r,
                "years": w.shape[1],
                "busy": format_month_ranges(busy_m),
                "quiet": format_month_ranges(quiet_m),
                "peak": int(months_vals[np.argmax(idx_vals)]),
                "peak_pct": float(idx_vals.max() - 1.0),
                "low": int(months_vals[np.argmin(idx_vals)]),
                "low_pct": float(idx_vals.min() - 1.0),
            }
        )
    d2_season = pd.DataFrame(season_rows).sort_values("ratio", ascending=False)

    reg_routes = (
        routes[(routes["year"] >= 2025) & (routes["flights"] > 0) & (routes["passengers"] > 0)]
        .groupby(["airline", "airport"], as_index=False)
        .size()
    )
    reg_routes = reg_routes[reg_routes["size"] >= 12][["airline", "airport"]]

    d2_rm25 = routes[
        (routes["year"] == 2025) & (routes["flights"] > 0) & (routes["passengers"] > 0)
    ].merge(reg_routes, on=["airline", "airport"], how="inner")

    d2_rm25["pax_idx"] = d2_rm25["passengers"] / d2_rm25.groupby(["airline", "airport"])["passengers"].transform("mean")
    d2_rm25["fl_idx"] = d2_rm25["flights"] / d2_rm25.groupby(["airline", "airport"])["flights"].transform("mean")

    # Region x carrier table (100+ route-months)
    regs_order = ["Japan", "Southeast Asia", "China", "Northeast Asia", "Europe", "Americas"]
    reg_tbl_rows = []
    for r in regs_order:
        row_d = {"Region": r}
        for c in D2_CARRIERS:
            sub_rc = d2_rm25[(d2_rm25["region"] == r) & (d2_rm25["carrier"] == c)]
            row_d[c] = f"{ols_slope_log(sub_rc)[1]:.2f}" if len(sub_rc) >= 100 else "–"
        reg_tbl_rows.append(row_d)
    d2_region_table = pd.DataFrame(reg_tbl_rows)

    # Transfer share by region x carrier (2025, >= 2000 flights)
    t_sub = routes[(routes["year"] == 2025) & (routes["region"].isin(D2_REGIONS))]
    d2_transfer_type = (
        t_sub.groupby(["region", "carrier"], as_index=False)
        .agg(passengers=("passengers", "sum"), transfer=("transfer", "sum"), flights=("flights", "sum"))
    )
    d2_transfer_type["share"] = d2_transfer_type["transfer"] / (
        d2_transfer_type["passengers"] + d2_transfer_type["transfer"]
    )
    d2_transfer_type = d2_transfer_type[d2_transfer_type["flights"] >= 2000]

    d2_transfer_all = (
        routes[routes["year"] == 2025]
        .groupby("carrier", as_index=False)
        .agg(passengers=("passengers", "sum"), transfer=("transfer", "sum"))
    )
    d2_transfer_all["share"] = d2_transfer_all["transfer"] / (
        d2_transfer_all["passengers"] + d2_transfer_all["transfer"]
    )

    am_25 = routes[(routes["year"] == 2025) & (routes["region"] == "Americas")]
    am_fsc_flight_share = float(
        am_25.loc[am_25["carrier"] == "Korean full-service", "flights"].sum() / am_25["flights"].sum()
    )

    # Air Premia share on Americas Korean LCC
    lcc_am = d2_rm25[(d2_rm25["region"] == "Americas") & (d2_rm25["carrier"] == "Korean LCC")]
    yp_share = float((lcc_am["airline_code"] == "YP").mean()) if "airline_code" in lcc_am.columns and len(lcc_am) > 0 else 1.0

    # Tab 3: Total year buffer (2018-2025)
    tot_rows = []
    for r in D2_REGIONS:
        for c in D2_CARRIERS:
            sub = routes[
                (routes["region"] == r)
                & (routes["carrier"] == c)
                & (routes["year"].isin(D2_SHARE_YEARS))
            ]
            if sub.empty:
                continue
            m = sub.groupby(["year", "month"], as_index=False).agg(
                l=("passengers", "sum"), t=("transfer", "sum")
            )
            m["days"] = [days_in_month(y, mo) for y, mo in zip(m["year"], m["month"])]
            m["l"] = m["l"] / m["days"]
            m["a"] = m["l"] + m["t"] / m["days"]
            yr_stats = []
            for yr, grp in m.groupby("year"):
                if len(grp) == 12 and grp["l"].sum() > 0:
                    l_idx = grp["l"] / grp["l"].mean()
                    a_idx = grp["a"] / grp["a"].mean()
                    yr_stats.append(
                        {
                            "year": yr,
                            "sd_l": float(l_idx.std(ddof=1)),
                            "sd_a": float(a_idx.std(ddof=1)),
                            "q_l": float(l_idx[grp["month"].isin([1, 2, 3])].mean() - 1.0),
                            "q_a": float(a_idx[grp["month"].isin([1, 2, 3])].mean() - 1.0),
                        }
                    )
            if yr_stats:
                df_y = pd.DataFrame(yr_stats)
                tot_rows.append(
                    {
                        "region": r,
                        "carrier": c,
                        "years": len(df_y),
                        "sd_l": df_y["sd_l"].mean(),
                        "sd_a": df_y["sd_a"].mean(),
                        "removed": 1.0 - df_y["sd_a"].mean() / df_y["sd_l"].mean(),
                        "by_year": df_y,
                    }
                )
    d2_total_all = pd.DataFrame(tot_rows)

    # Transfer share in Americas FSC across 2018-2025
    am_fsc_m = (
        routes[
            (routes["region"] == "Americas")
            & (routes["carrier"] == "Korean full-service")
            & (routes["year"].isin(D2_SHARE_YEARS))
        ]
        .groupby(["year", "month"], as_index=False)
        .agg(passengers=("passengers", "sum"), transfer=("transfer", "sum"))
    )
    am_fsc_m["share"] = am_fsc_m["transfer"] / (am_fsc_m["passengers"] + am_fsc_m["transfer"])
    off_mean = float(am_fsc_m[am_fsc_m["month"].isin([1, 2, 3])]["share"].mean())
    peak_mean = float(am_fsc_m[am_fsc_m["month"].isin([9, 10])]["share"].mean())

    return {
        "routes": routes,
        "d2_demand_avg": d2_demand_avg,
        "d2_season": d2_season,
        "d2_rm25": d2_rm25,
        "d2_region_table": d2_region_table,
        "d2_transfer_type": d2_transfer_type,
        "d2_transfer_all": d2_transfer_all,
        "am_fsc_flight_share": am_fsc_flight_share,
        "yp_share": yp_share,
        "d2_total_all": d2_total_all,
        "off_mean": off_mean,
        "peak_mean": peak_mean,
    }


# ==============================================================================
# MAIN NAVIGATION
# ==============================================================================
st.title("🐿️ Chipmunk")
main_tabs = st.tabs(["PCA", "Data 1", "Data 2", "AI"])

# ==============================================================================
# TAB 1: PCA
# ==============================================================================
with main_tabs[0]:
    pca = load_pca_bundle()
    meta_df = pca["meta"]
    cat_levels = pca["category_levels"]
    cat_colors = pca["category_colors"]

    if "cat_id" not in st.session_state:
        st.session_state["cat_id"] = int(meta_df["id"].iloc[0])
    if "K_slider" not in st.session_state:
        st.session_state["K_slider"] = min(20, pca["k_max"])

    with st.sidebar:
        st.header("PCA Controls")
        cat_id = st.number_input(
            f"Catalogue ID ({meta_df['id'].min()}–{meta_df['id'].max()})",
            min_value=int(meta_df["id"].min()),
            max_value=int(meta_df["id"].max()),
            step=1,
            key="cat_id",
        )
        K_val = st.slider(
            "Number of Principal Components (K)",
            min_value=1,
            max_value=pca["k_max"],
            step=1,
            key="K_slider",
        )
        if st.button(f"Use best K (K = {pca['loo_best_k']})", type="primary"):
            st.session_state["K_slider"] = pca["loo_best_k"]
            st.rerun()
        st.caption("Best K = the K with the highest leave-one-out accuracy (Explain PCA → tab 3).")

        st.divider()
        st.markdown("**Try a tied vote**")
        st.caption(
            "At K = 20, these shoes get a 2 : 2 : 1 vote. Click one to load it (K is set to 20) and see how the tie is broken under the Top 5 table."
        )
        t_cols = st.columns(4)
        for idx_btn, tid in enumerate([26, 43, 575, 2]):
            if t_cols[idx_btn].button(f"ID {tid}", key=f"tie_{tid}"):
                st.session_state["K_slider"] = 20
                st.session_state["cat_id"] = tid
                st.rerun()
        st.caption(
            "ID 575 and ID 2: the nearest shoe's category loses because it has only 1 vote (ID 2 ends up wrong)."
        )

    pca_subtabs = st.tabs(["Shoe Search", "Explain PCA", "Upload"])

    # --- PCA Subtab 1: Shoe Search ---
    with pca_subtabs[0]:
        match_rows = np.where(meta_df["id"].values == int(cat_id))[0]
        if len(match_rows) == 0:
            st.error("Catalogue ID not found.")
        else:
            q_row = int(match_rows[0])
            q_vec = pca["X"][q_row]
            q_actual = meta_df["category"].iloc[q_row]
            search_res = find_similar_shoes(pca, q_vec, K_val, exclude_id=int(cat_id))
            correct = search_res["prediction"].lower() == q_actual.lower()

            badges_html = " ".join(cat_badge(c, cat_colors) for c in cat_levels)
            st.markdown(f"**Category colors:** {badges_html}", unsafe_allow_html=True)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Predicted category", search_res["prediction"])
            m2.metric("Actual category", q_actual)
            m3.metric("Result", "Correct" if correct else "Incorrect")
            m4.metric(
                "Nearest distance",
                f"{search_res['top5']['Distance'].iloc[0]:.1f}",
                f"ID {search_res['best_id']} at K = {K_val}",
            )

            st.divider()
            c_left, c_right = st.columns([5, 7])
            with c_left:
                st.subheader("Best Match")
                bm_row = int(np.where(meta_df["id"].values == search_res["best_id"])[0][0])
                st.pyplot(render_shoe_fig(pca["X"][bm_row], f"Catalogue ID {search_res['best_id']}"))
            with c_right:
                st.subheader("Top 5 Similar Shoes")
                top5_html_df = search_res["top5"].copy()
                top5_html_df["Category"] = [cat_badge(c, cat_colors) for c in top5_html_df["Category"]]
                st.markdown(top5_html_df.to_html(escape=False, index=False, classes="styled-table"), unsafe_allow_html=True)

                cats_list = search_res["top5"]["Category"].tolist()
                counts = {}
                for c in cats_list:
                    counts[c] = counts.get(c, 0) + 1
                vote_html = " &nbsp; ".join(
                    f"{cat_badge(c, cat_colors)} <b>{cnt}</b>" for c, cnt in counts.items()
                )
                st.markdown(f"**Votes:** {vote_html}", unsafe_allow_html=True)
                max_n = max(counts.values())
                tied = [c for c, cnt in counts.items() if cnt == max_n]
                if len(tied) > 1:
                    rank_pos = cats_list.index(search_res["prediction"]) + 1
                    st.caption(
                        f"Tie between {' and '.join(tied)} ({max_n} votes each). "
                        f"{search_res['prediction']} is chosen because its closest shoe is at rank #{rank_pos}, ahead of the other tied categories."
                    )
                else:
                    st.caption(f"{search_res['prediction']} has the most votes ({max_n} of {NEIGHBORS}).")

            st.subheader("Top 5 Nearest Neighbors")
            g_cols = st.columns(NEIGHBORS)
            for j in range(NEIGHBORS):
                nid = int(search_res["top5"]["ID"].iloc[j])
                ncat = search_res["top5"]["Category"].iloc[j]
                ndist = search_res["top5"]["Distance"].iloc[j]
                nrow = int(np.where(meta_df["id"].values == nid)[0][0])
                with g_cols[j]:
                    st.pyplot(
                        render_shoe_fig(
                            pca["X"][nrow],
                            f"#{j+1} ID {nid}\n{ncat}",
                            bottom=f"Distance = {ndist:.2f}",
                        )
                    )
            st.caption(
                "Distance = Euclidean distance to the selected shoe using its first K PC scores (smaller = more similar)."
            )

            with st.expander("How are the distance and the predicted category decided?"):
                st.markdown(
                    """
1. **Distance:** Every shoe is turned into K numbers (its PC scores). The distance between the selected shoe ($q$) and a catalogue shoe ($s$) is the straight-line (Euclidean) distance between their K scores:
   $$d(q, s) = \\sqrt{\\sum_{k=1}^{K} (q_k - s_k)^2}$$
   A smaller distance means a more similar shoe. The selected shoe itself is left out, so it cannot match itself. Because only the first K scores are used, the distances and even the ranking can change when you move the K slider.
2. **Majority vote:** The 5 nearest shoes each vote for their own category, and the category with the most votes is the prediction.
3. **Tie-break:** If two categories get the same number of votes, the one whose shoe appears first in the ranking (i.e., the closest shoe) wins.

| Top 5 categories (rank 1 → 5) | Votes | Prediction |
| :--- | :--- | :--- |
| Shoes, Shoes, Slippers, Boots, Boots | Shoes 2 · Boots 2 · Slippers 1 | Shoes (tied with Boots, but Shoes is at rank 1) |
| Slippers, Boots, Shoes, Shoes, Boots | Boots 2 · Shoes 2 · Slippers 1 | Boots (first tied shoe is at rank 2; Slippers is closest but has only 1 vote) |
                    """
                )
                if Path("www/distance.jpg").exists():
                    st.image("www/distance.jpg")
                st.caption(
                    "Illustrative examples. For real tied votes, click ID 26 or ID 43 under 'Try a tied vote' in the sidebar."
                )

            st.divider()
            st.subheader("PCA Image Comparison")
            ic1, ic2, ic3 = st.columns(3)
            with ic1:
                st.pyplot(render_shoe_fig(q_vec, "Selected Shoe"))
            with ic2:
                st.pyplot(render_shoe_fig(pca["x_bar"], "Average Shoe"))
            with ic3:
                rec_vec = reconstruct_shoe(pca, q_vec, K_val)
                st.pyplot(render_shoe_fig(rec_vec, "PCA Reconstruction"))

            cum_var = float(np.cumsum(pca["var_explained"])[K_val - 1])
            lost_pct = 100.0 * detail_lost_single(pca, q_vec, K_val)
            avg_loss_str = ", ".join(
                f"{cn} {100.0 * pca['lost_by_cat'][cn][K_val - 1]:.0f}%" for cn in cat_levels
            )
            recon_caption = (
                f"K = {K_val} keeps {cum_var:.1f}% of the pixel variation across catalogue photos. "
                f"This shoe loses {lost_pct:.0f}% of its detail (its difference from the Average Shoe). "
                f"Average loss: {avg_loss_str}."
            )
            st.markdown(
                f"""
                <div class="d1-method-grid">
                  <div><b>Selected Shoe</b><p style="margin-top:6px;">The chosen catalogue photo, stored as a 64 × 64 grayscale image: 4,096 numbers from 0 (black) to 255 (white). This shoe itself is excluded from the search results.</p></div>
                  <div><b>Average Shoe</b><p style="margin-top:6px;">The pixel-by-pixel average of all catalogue photos. Sharp areas are where most shoes look alike; blurry areas are where they differ. Every shoe is described by how it differs from this image.</p></div>
                  <div><b>PCA Reconstruction</b><p style="margin-top:6px;">The selected shoe rebuilt from only K numbers: Average + score<sub>1</sub> × PC<sub>1</sub> + … + score<sub>K</sub> × PC<sub>K</sub>. Fine details are lost when K is small.</p><p><b>{recon_caption}</b></p><p>Shoe Search measures distances using these same K numbers, so details missing here are also ignored by the search.</p></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.expander("What do these three images show?"):
                st.markdown(
                    """
**How the app sees a shoe:** Selected − Average = how this shoe differs from a typical shoe → that difference is compressed into K numbers (PC scores) → Average + those K numbers = Reconstruction.
1. **Selected − Average:** Subtracting the Average Shoe from the Selected Shoe leaves only what makes this shoe different from a typical shoe, for example a higher ankle or a darker sole.
2. **Compressed into K numbers:** From the whole catalogue, PCA has learned the most common patterns of difference between shoes (the principal components). Each PC score says how strongly one of these patterns appears in this shoe, so K numbers replace 4,096 pixels.
3. **Average + those K numbers:** Starting from the Average Shoe and adding each pattern in the amount given by its score rebuilds the shoe. The closer the Reconstruction looks to the original, the better the K numbers describe the shoe.
                    """
                )

    # --- PCA Subtab 2: Explain PCA ---
    with pca_subtabs[1]:
        best_k = pca["loo_best_k"]
        best_acc_vec = pca["loo_by_cat"][best_k - 1]
        easiest = cat_levels[int(np.argmax(best_acc_vec))]
        hardest = cat_levels[int(np.argmin(best_acc_vec))]
        hard_curve = pca["loo_by_cat"][:, cat_levels.index(hardest)]

        st.subheader("Explain PCA | What PCA learns about shoes, and where it fails")
        xp_question("Key findings")
        st.markdown(
            f"""
1. PCA's two biggest patterns are overall brightness (PC1, {pca['var_explained'][0]:.0f}% of pixel variation) and shaft height (PC2, {pca['var_explained'][1]:.0f}%), not small details such as straps.
2. So {easiest.lower()} are easy to recognise ({100*best_acc_vec.max():.0f}% correct) but {hardest.lower()} are not ({100*best_acc_vec.min():.0f}%); overall accuracy is {100*pca['loo_overall'][best_k-1]:.0f}% at the best K = {best_k}.
3. Adding PCs does not fix this: {hardest.lower()} accuracy peaks at {100*hard_curve.max():.0f}% (K = {int(np.argmax(hard_curve))+1}) and ends at {100*hard_curve[-1]:.0f}% (K = {pca['k_max']}).
4. Better ways of using the PC scores help only a little: the best idea reaches {100*pca['methods_acc'][:, 0].max():.0f}% (from {100*pca['methods_acc'][0, 0]:.0f}%), so the limit is in the 64 × 64 grayscale images.
            """
        )
        st.caption(
            "Each tab below answers one question: a short answer, the graphs that support it, and what we learned. The selected shoe and the K slider in the sidebar still apply."
        )

        xp_tabs = st.tabs(
            [
                "1. What does PCA look at?",
                "2. Which shoes can it tell apart?",
                "3. How many PCs, and what is the limit?",
                "4. Can we do better?",
            ]
        )

        # ---- Tab 1 ----
        with xp_tabs[0]:
            xp_question("Question: PCA turns 4,096 pixels into a few patterns. What are those patterns?")
            xp_answer(
                f"The biggest patterns are overall brightness (PC1, {pca['var_explained'][0]:.0f}%) and shaft height (PC2, {pca['var_explained'][1]:.0f}%), not details like straps or open toes."
            )
            st.markdown("##### The average shoe")
            c_avg, c_txt = st.columns([4, 8])
            with c_avg:
                st.pyplot(render_shoe_fig(pca["x_bar"], "Average shoe"))
            with c_txt:
                xp_reading(
                    """
                    <ul>
                      <li><b>Sharp sole and toe:</b> almost every catalogue shoe has them in the same place.</li>
                      <li><b>Blurry area above the ankle:</b> this is where shoes differ most, because some shoes have a tall shaft and most do not.</li>
                    </ul>
                    """
                )

            st.markdown("##### The four biggest patterns (eigenshoes)")
            st.markdown(
                '<div class="shoe-caption"><span class="pca-swatch" style="background:#C64342;"></span>red and '
                '<span class="pca-swatch" style="background:#245A9C;"></span>blue areas change in opposite directions; white areas barely matter. The % is the share of all pixel variation.</div>',
                unsafe_allow_html=True,
            )
            e_cols = st.columns(4)
            for k in range(4):
                with e_cols[k]:
                    st.pyplot(
                        render_shoe_fig(
                            pca["loadings"][:, k],
                            f"PC{k+1} ({pca['var_explained'][k]:.1f}%)",
                            signed=True,
                        )
                    )
            xp_reading(
                """
                <ul>
                  <li><b>PC1 (brightness):</b> one color over the whole shoe, so the biggest difference between photos is how dark or bright the shoe is overall.</li>
                  <li><b>PC2 (shaft height):</b> the ankle and shaft against the toe and heel, so a tall-shafted shoe sits at one end and a low shoe at the other.</li>
                  <li><b>PC3, PC4:</b> smaller contrasts between parts of the shoe. Details such as straps or open toes are too small to appear among the biggest patterns.</li>
                </ul>
                """
            )
            xp_learned(
                "PCA does not know the categories. It ranks patterns by how much they vary across photos, so its biggest patterns are brightness and shaft height. "
                "<b>Whether a pattern helps to tell categories apart is a different question:</b> tab 2 answers it."
            )

        # ---- Tab 2 ----
        with xp_tabs[1]:
            xp_question("Question: using these patterns, which categories are recognised well, and why?")
            easiest_idx = cat_levels.index(easiest)
            xp_answer(
                f"Only {easiest.lower()} stand apart ({100*pca['loo_by_cat'][K_val-1, easiest_idx]:.0f}% correct at K = {K_val}), because they are the only category marked by one big pattern: a tall shaft (PC2). The other categories share a low silhouette and overlap."
            )

            st.markdown("##### Each category on the two biggest patterns (PC1 and PC2)")
            q_row = int(np.where(meta_df["id"].values == int(cat_id))[0][0])
            s_res = find_similar_shoes(pca, pca["X"][q_row], K_val, exclude_id=int(cat_id))
            top5_rows = [int(np.where(meta_df["id"].values == i)[0][0]) for i in s_res["top5"]["ID"]]
            xy = pca["scores"][:, :2]
            shoe_hover = [f"ID: {i}<br>Category: {c}" for i, c in zip(meta_df["id"], meta_df["category"])]

            nrows_sub = int(np.ceil(len(cat_levels) / 2))
            fig_map = make_subplots(
                rows=nrows_sub,
                cols=2,
                shared_xaxes=True,
                shared_yaxes=True,
                subplot_titles=[
                    f"<b>{cn}</b>: {100*pca['loo_by_cat'][K_val-1, i]:.0f}% correct at K = {K_val}"
                    for i, cn in enumerate(cat_levels)
                ],
            )
            for i, cn in enumerate(cat_levels):
                r_p = i // 2 + 1
                c_p = i % 2 + 1
                is_cat = meta_df["category"].values == cn
                first = i == 0
                fig_map.add_trace(
                    go.Scattergl(
                        x=xy[~is_cat, 0],
                        y=xy[~is_cat, 1],
                        mode="markers",
                        name="Other categories",
                        legendgroup="other",
                        showlegend=first,
                        marker=dict(color="#D5DBDF", size=4),
                        text=[shoe_hover[idx] for idx in np.where(~is_cat)[0]],
                        hoverinfo="text",
                    ),
                    row=r_p,
                    col=c_p,
                )
                fig_map.add_trace(
                    go.Scattergl(
                        x=xy[is_cat, 0],
                        y=xy[is_cat, 1],
                        mode="markers",
                        name=cn,
                        marker=dict(color=cat_colors[cn], size=5, opacity=0.8),
                        text=[shoe_hover[idx] for idx in np.where(is_cat)[0]],
                        hoverinfo="text",
                    ),
                    row=r_p,
                    col=c_p,
                )
                fig_map.add_trace(
                    go.Scatter(
                        x=xy[top5_rows, 0],
                        y=xy[top5_rows, 1],
                        mode="markers",
                        name="Top 5 matches",
                        legendgroup="top5",
                        showlegend=first,
                        marker=dict(color="#E74C3C", size=11, symbol="circle-open", line=dict(width=2)),
                        text=[f"Match #{rk+1}<br>{shoe_hover[idx]}" for rk, idx in enumerate(top5_rows)],
                        hoverinfo="text",
                    ),
                    row=r_p,
                    col=c_p,
                )
                fig_map.add_trace(
                    go.Scatter(
                        x=[xy[q_row, 0]],
                        y=[xy[q_row, 1]],
                        mode="markers",
                        name="Selected photo",
                        legendgroup="sel",
                        showlegend=first,
                        marker=dict(color="black", size=12, symbol="diamond", line=dict(color="#FFD43B", width=2)),
                        text=[f"Selected ID: {int(cat_id)}"],
                        hoverinfo="text",
                    ),
                    row=r_p,
                    col=c_p,
                )
            fig_map.update_xaxes(title_text=f"PC1: brightness ({pca['var_explained'][0]:.1f}%)", row=nrows_sub)
            fig_map.update_yaxes(title_text=f"PC2: shaft height ({pca['var_explained'][1]:.1f}%)", col=1)
            fig_map.update_layout(height=700, legend=dict(orientation="h", y=-0.1))
            st.plotly_chart(fig_map, use_container_width=True)
            xp_reading(
                """
                <ul>
                  <li>Each panel colors one category; all other shoes are gray. The panel title is that category's accuracy at the current K.</li>
                  <li><b>Boots</b> sit in the upper part (high PC2 = tall shaft), mostly apart from the gray cloud.</li>
                  <li><b>Sandals, slippers and shoes</b> all sit in the lower part and overlap each other, so PC1 and PC2 cannot separate them.</li>
                  <li>Black diamond = the selected shoe, red circles = its Top 5 matches. Hover over a dot to see its ID.</li>
                </ul>
                """
            )

            st.markdown("##### How each category differs from the average shoe")
            bound = max(float(np.max(np.abs(d))) for d in pca["cat_diff"].values())
            d_cols = st.columns(len(cat_levels))
            diff_sizes = {}
            for idx_c, cn in enumerate(cat_levels):
                diff_vec = pca["cat_diff"][cn]
                rmse_diff = float(np.sqrt(np.mean(diff_vec**2)))
                diff_sizes[cn] = rmse_diff
                with d_cols[idx_c]:
                    st.pyplot(
                        render_shoe_fig(
                            diff_vec,
                            f"{cn} - average",
                            signed=True,
                            bound=bound,
                            title_col=cat_colors[cn],
                            bottom=f"difference size {rmse_diff:.1f}",
                        )
                    )
            alike_pair = pca["most_alike"]["pair"]
            alike_r = pca["most_alike"]["r"]
            min_diff_cat = min(diff_sizes, key=diff_sizes.get)
            diff_size_str = ", ".join(f"{cn} {val:.1f}" for cn, val in diff_sizes.items())
            xp_reading(
                f"""
                <ul>
                  <li>Each image = the average shoe of one category minus the average of all shoes, on the same color scale (red = brighter, blue = darker than average).</li>
                  <li><b>Boots</b> show strong colors around the ankle and shaft: one clear feature marks them out.</li>
                  <li>{alike_pair[0]} and {alike_pair[1]} differ from the average in the most similar way (correlation r = {alike_r:.2f}; 1 = identical pattern), so their average shapes are hard to tell apart.</li>
                  <li>Difference size (under each image, average pixel difference): {diff_size_str}. {min_diff_cat} are the closest to the average shoe, so they have no strong pattern of their own.</li>
                </ul>
                """
            )

            st.markdown("##### So which PCs do separate each category?")
            pc_labels = [f"PC{p+1}" for p in range(pca["pc_t_stats"].shape[0])]
            y_max_t = 1.15 * float(np.max(pca["pc_t_stats"]))
            fig_t = make_subplots(rows=nrows_sub, cols=2, shared_xaxes=True, subplot_titles=[f"<b>{cn}</b>" for cn in cat_levels])
            for j, cn in enumerate(cat_levels):
                r_p = j // 2 + 1
                c_p = j % 2 + 1
                t_vals = pca["pc_t_stats"][:, j]
                top2 = set(pca["best_t_pcs"][:, j].tolist())
                bar_cols = ["#18BC9C" if idx_p in top2 else "#BDC3C7" for idx_p in range(len(pc_labels))]
                fig_t.add_trace(
                    go.Bar(
                        x=pc_labels,
                        y=t_vals,
                        marker_color=bar_cols,
                        showlegend=False,
                        text=[f"{v:.1f}" if idx_p in top2 else "" for idx_p, v in enumerate(t_vals)],
                        textposition="outside",
                        hovertext=[f"{cn} vs. all other shoes<br>{pl}: |t| = {tv:.1f}" for pl, tv in zip(pc_labels, t_vals)],
                        hoverinfo="text",
                    ),
                    row=r_p,
                    col=c_p,
                )
                fig_t.update_yaxes(range=[0, y_max_t], row=r_p, col=c_p)
            fig_t.update_layout(height=440)
            st.plotly_chart(fig_t, use_container_width=True)

            best_t_per_cat = {cn: float(np.max(pca["pc_t_stats"][:, j])) for j, cn in enumerate(cat_levels)}
            top_pc_per_cat = {cn: int(pca["best_t_pcs"][0, j]) + 1 for j, cn in enumerate(cat_levels)}
            strong_cat = max(best_t_per_cat, key=best_t_per_cat.get)
            others_cats = [c for c in cat_levels if c != strong_cat]
            others_desc = ", ".join(
                f"{cat_badge(c, cat_colors)} PC{top_pc_per_cat[c]} {best_t_per_cat[c]:.1f}" for c in others_cats
            )
            ovr_acc = 100.0 * pca["methods_acc"][pca["method_names"].index("One-vs-rest (2 PCs per category)"), 0]
            gain_5chk = 100.0 * (
                pca["methods_acc"][pca["method_names"].index("Standardized + 5-check"), 0]
                - pca["methods_acc"][pca["method_names"].index("Standardized PCs"), 0]
            )
            xp_reading(
                f"""
                <ul>
                  <li>Each panel compares one category with all other shoes on PC1–PC10. A taller bar (larger |t|) means the category sits further from the other shoes on that PC. Green = that category's top 2 PCs (value on top).</li>
                  <li><b>All four panels use the same scale,</b> so the bars can be compared between categories.</li>
                  <li>{cat_badge(strong_cat, cat_colors)} are set apart by one PC: PC{top_pc_per_cat[strong_cat]} reaches |t| = {best_t_per_cat[strong_cat]:.1f}.</li>
                  <li>For the others even the best PC is much smaller: {others_desc} ({100*min(best_t_per_cat[c] for c in others_cats)/best_t_per_cat[strong_cat]:.0f}% to {100*max(best_t_per_cat[c] for c in others_cats)/best_t_per_cat[strong_cat]:.0f}% of the {strong_cat.lower()}' PC{top_pc_per_cat[strong_cat]}). Every other PC is lower still.</li>
                  <li><b>So no single PC, or pair of PCs, separates sandals, shoes and slippers.</b> Using only each category's top 2 PCs reaches just {ovr_acc:.0f}%, and giving them 3 times the weight adds {gain_5chk:.1f} points (tab 4).</li>
                </ul>
                """
            )

            st.markdown("##### Where the wrong predictions go (confusion matrix)")
            S_cur = pca["scores"][:, :K_val]
            sq_cur = np.sum(S_cur**2, axis=1, keepdims=True)
            D_cur = sq_cur + sq_cur.T - 2.0 * (S_cur @ S_cur.T)
            np.fill_diagonal(D_cur, np.inf)
            cats_arr = meta_df["category"].to_numpy(dtype=str)
            preds_cur = np.array(
                [predict_category_r_tiebreak(cats_arr[np.argsort(D_cur[i])[:NEIGHBORS]].tolist()) for i in range(len(cats_arr))]
            )
            cm_df = pd.crosstab(
                pd.Categorical(cats_arr, categories=cat_levels),
                pd.Categorical(preds_cur, categories=cat_levels),
                rownames=["Actual"],
                colnames=["Predicted"],
                dropna=False,
            )
            cm_vals = cm_df.values
            cm_pct = 100.0 * cm_vals / np.maximum(cm_vals.sum(axis=1, keepdims=True), 1)
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=cm_pct,
                    x=cat_levels,
                    y=cat_levels,
                    colorscale=[[0, "#FFFFFF"], [1, "#2A9D8F"]],
                    zmin=0,
                    zmax=100,
                    colorbar=dict(title="% of row"),
                    text=[[f"{cm_vals[r, c]}<br>({cm_pct[r, c]:.0f}%)" for c in range(len(cat_levels))] for r in range(len(cat_levels))],
                    texttemplate="%{text}",
                    hovertext=[[f"Real: {cat_levels[r]}<br>Predicted: {cat_levels[c]}<br>{cm_vals[r, c]} shoes ({cm_pct[r, c]:.0f}%)" for c in range(len(cat_levels))] for r in range(len(cat_levels))],
                    hoverinfo="text",
                )
            )
            fig_cm.update_layout(
                xaxis=dict(title="Predicted category", side="top"),
                yaxis=dict(title="Real category", autorange="reversed"),
                height=380,
            )
            st.plotly_chart(fig_cm, use_container_width=True)

            cm_bullets = []
            for r_i, cn in enumerate(cat_levels):
                row_c = cm_vals[r_i]
                tot_r = row_c.sum()
                corr_r = row_c[r_i]
                wrong_mask = [c_i for c_i in range(len(cat_levels)) if c_i != r_i]
                wrong_sum = sum(row_c[c_i] for c_i in wrong_mask)
                txt = f"{100.0 * corr_r / max(tot_r, 1):.0f}% correct"
                if wrong_sum > 0:
                    top_w_idx = max(wrong_mask, key=lambda c_i: row_c[c_i])
                    txt += f"; most mistakes are predicted as {cat_levels[top_w_idx]} ({row_c[top_w_idx]} of {wrong_sum} mistakes)."
                cm_bullets.append(f"<li>{cat_badge(cn, cat_colors)} {txt}</li>")

            off_vals = cm_vals.copy()
            np.fill_diagonal(off_vals, -1)
            max_off_pos = np.unravel_index(np.argmax(off_vals), off_vals.shape)
            from_c = cat_levels[max_off_pos[0]]
            to_c = cat_levels[max_off_pos[1]]
            extra_note = (
                " A sandal can look like a slipper with holes, but a slipper rarely looks like a sandal."
                if (from_c == "Sandals" and to_c == "Slippers")
                else ""
            )
            cm_bullets.append(
                f"<li><b>Mistakes are one-sided:</b> {cm_vals[max_off_pos[0], max_off_pos[1]]} {from_c.lower()} are predicted as {to_c.lower()}, "
                f"but only {cm_vals[max_off_pos[1], max_off_pos[0]]} {to_c.lower()} are predicted as {from_c.lower()}.{extra_note}</li>"
            )
            xp_reading(
                f"<p>Rows = real category, columns = predicted category, using the 5 nearest neighbours at the current K (each shoe is left out of its own search). The diagonal is correct; darker cells off the diagonal show which categories are confused.</p><ul>{''.join(cm_bullets)}</ul>"
            )

            xp_learned(
                "Classification works when a category's defining feature is also one of PCA's biggest patterns: the shaft of a boot is PC2. "
                "<b>When the difference is small and varies from shoe to shoe (sandal straps, slipper shapes),</b> "
                "the categories overlap and the 5 nearest neighbours often vote for the wrong one, mostly in one direction: a sandal looks like a slipper with holes, but a slipper rarely looks like a sandal. "
                "Their differences live in smaller PCs (for example PC3 and PC6 for shoes), which is why many PCs are needed (tab 3) and why giving those PCs more weight helps a little (tab 4)."
            )

        # ---- Tab 3 ----
        with xp_tabs[2]:
            xp_question("Question: if some categories are hard, does adding more PCs help?")
            xp_answer(
                f"No. Overall accuracy levels off at about {100*pca['loo_overall'][best_k-1]:.0f}% (best K = {best_k}), and {hardest.lower()} even get worse with more PCs: {100*hard_curve.max():.0f}% at K = {int(np.argmax(hard_curve))+1}, {100*hard_curve[-1]:.0f}% at K = {pca['k_max']}."
            )

            st.markdown("##### Accuracy for each category as K grows")
            fig_acc = go.Figure()
            ks_x = np.arange(1, pca["k_max"] + 1)
            fig_acc.add_trace(
                go.Scatter(
                    x=ks_x,
                    y=100.0 * pca["loo_overall"],
                    mode="lines",
                    name="Overall",
                    line=dict(color="black", width=4),
                    hovertext=[f"Overall<br>K = {k}: {100*v:.1f}%" for k, v in zip(ks_x, pca["loo_overall"])],
                    hoverinfo="text",
                )
            )
            for j, cn in enumerate(cat_levels):
                acc_c = 100.0 * pca["loo_by_cat"][:, j]
                fig_acc.add_trace(
                    go.Scatter(
                        x=ks_x,
                        y=acc_c,
                        mode="lines",
                        name=cn,
                        line=dict(color=cat_colors[cn], width=2, dash="dash"),
                        hovertext=[f"{cn}<br>K = {k}: {v:.1f}%" for k, v in zip(ks_x, acc_c)],
                        hoverinfo="text",
                    )
                )
            fig_acc.add_vline(x=K_val, line_dash="dot", line_color="#E76F51", annotation_text=f"Selected K = {K_val}")
            fig_acc.add_vline(x=best_k, line_dash="dash", line_color="gray", annotation_text=f"Best K = {best_k}")
            fig_acc.update_layout(
                xaxis_title="Number of PCs (K)",
                yaxis_title="Leave-one-out accuracy (%)",
                yaxis_range=[0, 100],
                legend=dict(orientation="h", y=-0.2),
                height=420,
            )
            st.plotly_chart(fig_acc, use_container_width=True)

            acc_bullets = []
            for j, cn in enumerate(cat_levels):
                acc_c = pca["loo_by_cat"][:, j]
                acc_bullets.append(
                    f"<li>{cat_badge(cn, cat_colors)} best {100*acc_c.max():.0f}% at K = {int(np.argmax(acc_c))+1}; "
                    f"{100*acc_c[best_k-1]:.0f}% at the best overall K = {best_k}; {100*acc_c[-1]:.0f}% at K = {pca['k_max']}.</li>"
                )
            xp_reading(
                f"<p>Each line is the leave-one-out accuracy for K = 1 to {pca['k_max']} (computed once in advance). Hover to see exact values; click a legend item to hide a line.</p>"
                f"<p>Overall accuracy rises quickly up to about K = 10–20, then stays flat around {100*pca['loo_overall'][best_k-1]:.0f}%. The best overall K ({best_k}) is a compromise between categories:</p>"
                f"<ul>{''.join(acc_bullets)}</ul>"
            )

            st.markdown("##### The selected shoe rebuilt from K patterns")
            q_row = int(np.where(meta_df["id"].values == int(cat_id))[0][0])
            q_vec = pca["X"][q_row]
            cum_var_all = np.cumsum(pca["var_explained"])
            ks_strip = sorted({1, 5, best_k, min(50, pca["k_max"]), K_val})
            ks_strip = [k for k in ks_strip if k <= pca["k_max"]]
            s_cols = st.columns(len(ks_strip) + 1)
            with s_cols[0]:
                st.pyplot(render_shoe_fig(q_vec, f"Original\n(ID {int(cat_id)})", bottom="all 4,096 pixels"))
            for idx_k, k_item in enumerate(ks_strip):
                labs = []
                if k_item == best_k:
                    labs.append("best K")
                if k_item == K_val:
                    labs.append("selected")
                sub_t = f"K = {k_item}" + (f"\n({', '.join(labs)})" if labs else "")
                with s_cols[idx_k + 1]:
                    st.pyplot(
                        render_shoe_fig(
                            reconstruct_shoe(pca, q_vec, k_item),
                            sub_t,
                            bottom=f"{cum_var_all[k_item - 1]:.0f}% variation",
                        )
                    )
            xp_reading(
                """
                <ul>
                  <li>Small K keeps only the silhouette; details come back as K grows. The % under each image is how much of all pixel variation those K patterns keep.</li>
                  <li>The pictures keep improving after the best K, but accuracy (above) does not: most added details differ between individual shoes, not between categories.</li>
                </ul>
                """
            )

            st.markdown("##### What PCA throws away: sandals lose the most")
            c_lost1, c_lost2 = st.columns([5, 7])
            lost_dict = {cn: 100.0 * float(pca["lost_by_cat"][cn][K_val - 1]) for cn in cat_levels}
            ord_lost = sorted(lost_dict.keys(), key=lambda c: lost_dict[c])
            with c_lost1:
                fig_lost = go.Figure(
                    go.Bar(
                        x=ord_lost,
                        y=[lost_dict[c] for c in ord_lost],
                        marker_color=[cat_colors[c] for c in ord_lost],
                        text=[f"{lost_dict[c]:.0f}%" for c in ord_lost],
                        textposition="outside",
                        cliponaxis=False,
                    )
                )
                fig_lost.update_layout(
                    title=f"Average detail lost at K = {K_val}",
                    yaxis=dict(title="Detail lost (%)", range=[0, 100]),
                    height=310,
                    margin=dict(t=45),
                )
                st.plotly_chart(fig_lost, use_container_width=True)
            with c_lost2:
                ex_cols = st.columns(4)
                examples_pair = [("Boots", 1142), ("Sandals", 116)]
                col_ptr = 0
                for ex_cat, ex_id in examples_pair:
                    match_ex = np.where(meta_df["id"].values == ex_id)[0]
                    ex_idx = int(match_ex[0]) if len(match_ex) > 0 else min(ex_id - 1, len(meta_df) - 1)
                    v_ex = pca["X"][ex_idx]
                    with ex_cols[col_ptr]:
                        st.pyplot(render_shoe_fig(v_ex, f"{ex_cat} {ex_id}\noriginal"))
                    with ex_cols[col_ptr + 1]:
                        st.pyplot(
                            render_shoe_fig(
                                reconstruct_shoe(pca, v_ex, K_val),
                                f"rebuilt from K = {K_val}",
                                bottom=f"{100*pca['lost_share'][ex_idx, K_val-1]:.0f}% detail lost",
                            )
                        )
                    col_ptr += 2

            lost_list_str = ", ".join(f"{cat_badge(c, cat_colors)} {lost_dict[c]:.0f}%" for c in ord_lost)
            xp_reading(
                f"""
                <ul>
                  <li>Detail lost = how much of a shoe's difference from the average shoe is missing after it is rebuilt from K PCs (0% = perfect copy). The bars follow the K slider.</li>
                  <li>At K = {K_val}: {lost_list_str}. {ord_lost[-1]} lose the most and {ord_lost[0].lower()} the least.</li>
                  <li><b>Sandal 116:</b> the open gaps between the straps are filled in, so the rebuilt sandal looks like a closed boot. Straps and holes are small and differ from sandal to sandal, so they are the first details PCA drops.</li>
                  <li>Shoe Search compares only these rebuilt versions, so a sandal without its holes is easily matched with slippers or shoes.</li>
                </ul>
                """
            )
            xp_learned(
                "More detail is not more useful information. After the best K, extra PCs mostly add details that differ from shoe to shoe, so they can even hurt a hard category. "
                "Sandals suffer most: their defining feature (open straps) is exactly the kind of detail PCA drops first. "
                "<b>More PCs cannot fix this. Tab 4 tests whether a better way of using the PC scores can.</b>"
            )

        # ---- Tab 4 ----
        with xp_tabs[3]:
            xp_question("Question: the PC scores stay the same. Can a better way of using them fix the hard categories?")
            acc_mat = pca["methods_acc"]
            m_names = pca["method_names"]
            best_m_idx = int(np.argmax(acc_mat[:, 0]))
            std_idx = m_names.index("Standardized PCs")
            std_gain = 100.0 * (acc_mat[std_idx, 0] - acc_mat[0, 0])
            xp_answer(
                f"A little. Giving every PC the same weight raises accuracy by {std_gain:.1f} points, and the best idea ({m_names[best_m_idx]}) reaches {100*acc_mat[best_m_idx, 0]:.1f}%, up from {100*acc_mat[0, 0]:.1f}%. But no idea goes above {int(np.ceil(100*acc_mat[:, 0].max()))}%: the limit is in the images, not in the method."
            )

            st.markdown("##### The ideas we tried")
            st.markdown(
                """
| Idea | What we changed | Why we tried it |
| :--- | :--- | :--- |
| **Change the vote** | Ask 3 or 9 nearest shoes instead of 5, or let closer shoes count more. | Maybe 5 votes are too few or too many, and ties (2 : 2 : 1) are decided by a fixed rule. |
| **Listen to the small PCs** | Divide each PC score by that PC's standard deviation, so 1 unit means '1 standard deviation away' on every PC. Like comparing people by height in cm and weight in tonnes: without rescaling, the measure with the bigger numbers decides alone. | PC1 and PC2 have the widest scores and decide most of the distance, but tab 2 shows that the other categories are separated by smaller PCs. |
| **5-check** | Classify each shoe 4 times, each time assuming one category and giving its top 2 PCs (by \|t\|) 3 times more weight. The assumed category that gets the most votes from its own check wins. | Each category has its own best PCs (tab 2), so each check looks at the shoe the way that category is best recognised. |
| **Use only each category's best PCs** | One-vs-rest: each category decides 'is it me?' using only its top 2 PCs. | If a category is defined by 2 PCs, maybe the other PCs only add noise. |
                """
            )

            # Worked standardization example
            sds_16 = pca["scores"][:, [0, 5]].std(axis=0, ddof=1)
            diff_16 = np.array([1000.0, 500.0])
            raw_16 = diff_16**2
            z_16 = (diff_16 / sds_16) ** 2
            std_tbl = pd.DataFrame(
                {
                    " ": ["PC1", "PC6"],
                    "Score difference": ["1,000", "500"],
                    "Current: difference squared": [
                        f"{raw_16[0]:,.0f} ({100*raw_16[0]/raw_16.sum():.0f}% of the distance)",
                        f"{raw_16[1]:,.0f} ({100*raw_16[1]/raw_16.sum():.0f}% of the distance)",
                    ],
                    "Usual spread (SD)": [f"{sds_16[0]:,.0f}", f"{sds_16[1]:,.0f}"],
                    "In SDs": [f"{diff_16[0]/sds_16[0]:.2f}", f"{diff_16[1]/sds_16[1]:.2f}"],
                    "Standardized: (in SDs) squared": [
                        f"{z_16[0]:.2f} ({100*z_16[0]/z_16.sum():.0f}% of the distance)",
                        f"{z_16[1]:.2f} ({100*z_16[1]/z_16.sum():.0f}% of the distance)",
                    ],
                }
            )
            st.markdown(
                '<div class="xp-reading"><span class="xp-label">How standardizing changes the distance: an example</span>'
                "<p>Distance between two shoes = square root of (PC1 difference)² + (PC2 difference)² + … . Suppose shoes A and B differ by 1,000 on PC1 and by 500 on PC6:</p>"
                + std_tbl.to_html(index=False, classes="styled-table")
                + f"<ul><li>Current: PC1 scores are spread much wider (SD {sds_16[0]:,.0f}) than PC6 scores (SD {sds_16[1]:,.0f}), so the PC1 difference takes {100*raw_16[0]/raw_16.sum():.0f}% of the distance and PC6 is almost ignored.</li>"
                + f"<li>But 1,000 on PC1 is only {diff_16[0]/sds_16[0]:.1f} usual steps, while 500 on PC6 is {diff_16[1]/sds_16[1]:.1f} usual steps: the shoes really differ more on PC6.</li>"
                + f"<li>Standardized: each difference is first divided by that PC's SD (like standard scores in exams), so PC6 now takes {100*z_16[1]/z_16.sum():.0f}% of the distance.</li>"
                + "<li>This matters because tab 2 shows that sandals, shoes and slippers are separated by small PCs (PC3, PC4, PC6), which the current distance hardly hears.</li></ul></div>",
                unsafe_allow_html=True,
            )

            st.markdown("##### Where the 5-check weights come from: a t-test for each category")
            st.write(
                "For every category we ran a t-test on each PC: does this category's average PC score differ from the average of all other shoes? A bigger |t| means the PC separates that category more clearly. The top 2 PCs of each category (the green bars in the tab 2 graph) are the ones the 5-check gives 3 times more weight:"
            )
            w_c1, w_c2 = st.columns(2)
            with w_c1:
                w_tbl = pd.DataFrame(
                    {
                        "Check": [f"Assume {cn}" for cn in cat_levels],
                        "PCs weighted x3": [
                            f"PC{pca['best_t_pcs'][0, j]+1}, PC{pca['best_t_pcs'][1, j]+1}"
                            for j in range(len(cat_levels))
                        ],
                        "Their |t|": [
                            f"{pca['pc_t_stats'][pca['best_t_pcs'][0, j], j]:.1f}, {pca['pc_t_stats'][pca['best_t_pcs'][1, j], j]:.1f}"
                            for j in range(len(cat_levels))
                        ],
                    }
                )
                st.dataframe(w_tbl, hide_index=True, use_container_width=True)
            with w_c2:
                xp_reading(
                    """
                    <span class="xp-label">How the t-test is used</span>
                    <ul>
                      <li>t = (category average - average of the rest) / standard error, using Welch's t-test (the two groups may have different spreads).</li>
                      <li>In tab 2 (same scale for every category), only the boots' PC2 is really tall. The best PCs of sandals, shoes and slippers are 2 to 3 times smaller, so even with 3 times the weight they change the result only a little.</li>
                      <li>In each check, the shoe is compared again with these 2 PCs counted 3 times; the category that most often wins its own check is the answer.</li>
                    </ul>
                    """
                )

            st.markdown(f"##### Leave-one-out accuracy of each idea (K = {best_k}, the best K)")
            view_col = st.radio("View accuracy for:", ["Overall"] + cat_levels, horizontal=True)
            col_idx = 0 if view_col == "Overall" else 1 + cat_levels.index(view_col)
            vals = 100.0 * acc_mat[:, col_idx]
            now_v = vals[0]
            ord_idx = list(range(len(m_names)))[::-1]
            bar_colors = [
                "#264653"
                if i == 0
                else ("#2A9D8F" if vals[i] > now_v + 0.5 else ("#E76F51" if vals[i] < now_v - 0.5 else "#A8B5BF"))
                for i in ord_idx
            ]
            fig_m = go.Figure(
                go.Bar(
                    x=[vals[i] for i in ord_idx],
                    y=[m_names[i] for i in ord_idx],
                    orientation="h",
                    marker_color=bar_colors,
                    text=[f"{vals[i]:.1f}%" for i in ord_idx],
                    textposition="outside",
                    hovertext=[
                        f"{m_names[i]}<br>{pca['method_groups'][m_names[i]]}<br>{view_col} accuracy: {vals[i]:.1f}% ({vals[i]-now_v:+.1f} vs. now)"
                        for i in ord_idx
                    ],
                    hoverinfo="text",
                )
            )
            fig_m.add_vline(x=now_v, line_dash="dash", line_color="#264653")
            fig_m.update_layout(
                xaxis=dict(title=f"{view_col} accuracy (%)", range=[0, 105]),
                height=430,
            )
            st.plotly_chart(fig_m, use_container_width=True)

            best_view_name = m_names[int(np.argmax(vals))]
            xp_reading(
                f"""
                <ul>
                  <li>Each bar is one idea; the dashed line is the current method. Teal = better than now, coral = worse. Choose a category above to see its accuracy only.</li>
                  <li>{view_col}: the current method gets {now_v:.1f}%; the best idea is {best_view_name} with {vals.max():.1f}%.</li>
                </ul>
                """
            )

            with st.expander("Show all numbers"):
                tbl_df = pd.DataFrame(
                    {
                        "Idea": [pca["method_groups"][m] for m in m_names],
                        "Method": m_names,
                        "Overall": [f"{100*v:.1f}%" for v in acc_mat[:, 0]],
                        **{
                            cn: [f"{100*v:.1f}%" for v in acc_mat[:, j + 1]]
                            for j, cn in enumerate(cat_levels)
                        },
                    }
                )
                st.dataframe(tbl_df, hide_index=True, use_container_width=True)
                st.caption(
                    "Each shoe is classified without itself, like Step 7. The ideas were chosen and tested on the same 2,000 shoes, so small gains (1-2 percentage points) may not hold on new photos."
                )

            xp_learned(
                "Using the scores better helps a little: giving the small PCs a voice is the only idea that clearly beats the current method. "
                "Changing the vote changes almost nothing, and using only 2 PCs per category loses too much information. "
                "<b>Every idea stops below about 80%, and sandals stay near 60%.</b> "
                "The missing information (straps, colour, material) is not in the 64 × 64 grayscale photos, so the next step is better images "
                "(higher resolution, colour) or an image model, not another way of voting."
            )

    # --- PCA Subtab 3: Upload ---
    with pca_subtabs[2]:
        st.subheader("Upload your own shoe photo")
        st.write(
            "Upload a photo and the app searches the catalogue for the 5 most similar shoes, exactly like Shoe Search: "
            "the photo is turned into K PC scores (K from the sidebar) and the 5 nearest catalogue shoes vote on the category."
        )
        u1, u2 = st.columns([5, 7])
        with u1:
            up_file = st.file_uploader("Choose a PNG or JPG image", type=["png", "jpg", "jpeg"])
            up_flip = st.checkbox("Flip left-right (if your shoe faces the other way)", value=False)
            st.caption(
                "For the best result: one shoe seen from the side, on a white or plain light background, filling most of the photo. "
                "The catalogue photos are like this, so other photos can match poorly."
            )
        if up_file is not None:
            up_vec = image_to_vector(up_file, flip=up_flip)
            up_res = find_similar_shoes(pca, up_vec, K_val)
            with u2:
                um1, um2 = st.columns(2)
                um1.metric("Predicted category", up_res["prediction"])
                um2.metric(
                    "Nearest distance",
                    f"{up_res['top5']['Distance'].iloc[0]:.1f}",
                    f"ID {up_res['best_id']} at K = {K_val}",
                )
                cats_u = up_res["top5"]["Category"].tolist()
                counts_u = {}
                for c in cats_u:
                    counts_u[c] = counts_u.get(c, 0) + 1
                vote_u_html = " &nbsp; ".join(
                    f"{cat_badge(c, cat_colors)} <b>{cnt}</b>" for c, cnt in counts_u.items()
                )
                st.markdown(f"**Votes:** {vote_u_html}", unsafe_allow_html=True)

            p1, p2 = st.columns(2)
            with p1:
                st.pyplot(render_shoe_fig(up_vec, "What the app sees (64 × 64 grayscale)"))
            with p2:
                st.pyplot(render_shoe_fig(reconstruct_shoe(pca, up_vec, K_val), "Rebuilt from K PC scores"))

            st.subheader("Top 5 Most Similar Catalogue Shoes")
            ug_cols = st.columns(NEIGHBORS)
            for j in range(NEIGHBORS):
                nid = int(up_res["top5"]["ID"].iloc[j])
                ncat = up_res["top5"]["Category"].iloc[j]
                ndist = up_res["top5"]["Distance"].iloc[j]
                nrow = int(np.where(meta_df["id"].values == nid)[0][0])
                with ug_cols[j]:
                    st.pyplot(
                        render_shoe_fig(
                            pca["X"][nrow],
                            f"#{j+1} ID {nid}\n{ncat}",
                            bottom=f"Distance = {ndist:.2f}",
                        )
                    )
            st.caption(
                "Distance = Euclidean distance between the K PC scores of your photo and of each catalogue shoe (smaller = more similar)."
            )


# ==============================================================================
# TAB 2: DATA 1 (K-POP & BILLBOARD EMOTION & SCENE ANALYSIS)
# ==============================================================================
with main_tabs[1]:
    st.markdown('<div class="d2-title">How pop-like have Korean songs become?</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="d2-subtitle">We counted the lyrics of the Melon year-end charts and the Billboard Year-End Hot 100 from 2006–2025 in 18 emotions and compared them.</div>',
        unsafe_allow_html=True,
    )
    d1 = load_data1_bundle()
    if d1 is None:
        st.warning(
            "Data 1 cache (`pre_final_final/cache/results_py/meta.json`) not found. "
            "Run `Rscript export_r_cache.R` once in the project root to export `results.rds`."
        )
    else:
        m1 = d1["meta"]
        EMO = m1["EMO"]
        EPAL_MAP = {
            "Romantic": "#D4537E",
            "Gleeful": "#E24B4A",
            "Confident": "#EF9F27",
            "Hopeful": "#1D9E75",
            "Mournful": "#185FA5",
            "Sad": "#7F77DD",
            "Brooding": "#639922",
            "Calm": "#85B7EB",
            "Dreamy": "#AFA9EC",
            "Earnest": "#BA7517",
            "Glad": "#F0997B",
            "Cheerful": "#97C459",
            "Excited": "#D85A30",
            "Angry": "#A32D2D",
            "Aggressive": "#5F5E5A",
            "Anxious": "#0F6E56",
            "Pessimistic": "#888780",
            "Gloomy": "#534AB7",
        }
        for e_nm in EMO:
            if e_nm not in EPAL_MAP:
                EPAL_MAP[e_nm] = "#9A9992"

        d1_subtabs = st.tabs(
            ["1. Direction & Topic", "2. Insights", "3. Analysis Process", "Recommendations", "Appendix"]
        )

        # ---- D1 Tab 1 ----
        with d1_subtabs[0]:
            st.subheader("1. Are K-pop and Billboard songs growing closer emotionally?")
            st.markdown("##### The question carried over from Project 2")
            c1, c2 = st.columns(2)
            eng_ym = m1["conf"]["valid"]["eng"]["ym"]
            engemo_yr = m1["engemo"]["yr"]
            with c1:
                st.write(
                    "In Project 2, we looked at how the share of English lyrics in songs released in Korea has grown, and analyzed how pop-like Korean songs are becoming."
                )
                st.write(
                    "This project keeps the same question, but also considers the emotions the lyrics express, to look more deeply at the relationship between English lyrics and emotion."
                )
                v1, v2 = st.columns(2)
                v1.metric("English share of lyrics (2006 → 2025)", f"{eng_ym[0]:.0f}% → {eng_ym[-1]:.0f}%")
                v2.metric("English share of emotion words", f"{100*engemo_yr[0]:.0f}% → {100*engemo_yr[-1]:.0f}%")
            with c2:
                st.markdown("##### English in K-pop lyrics (yearly average)")
                fig_eng = go.Figure()
                fig_eng.add_trace(
                    go.Scatter(
                        x=m1["years"],
                        y=eng_ym,
                        mode="lines+markers",
                        name="English share of all lyrics",
                        line=dict(color="#e3120b"),
                    )
                )
                fig_eng.add_trace(
                    go.Scatter(
                        x=m1["years"],
                        y=[100 * v for v in engemo_yr],
                        mode="lines+markers",
                        name="English share of emotion words",
                        line=dict(color="#2e6f8e"),
                    )
                )
                fig_eng.update_layout(yaxis_ticksuffix="%", yaxis_range=[0, None], height=300)
                st.plotly_chart(fig_eng, use_container_width=True)
                st.caption("Red: English share of all lyrics. Blue: English share of emotion words.")

            st.info(
                "**Stage 1 conclusion:** Both English lyrics and English emotion words grew in Korean songs. → Then did the **emotions** songs express also come to resemble pop songs?"
            )

            st.markdown("##### Two analyses")
            a_c1, a_c2 = st.columns(2)
            with a_c1:
                st.markdown(
                    """
                    <div class="r-card">
                      <h4>Emotion analysis <small>(Steps ①–③)</small></h4>
                      <p>We counted the emotion words in lyrics into 18 emotions (Hu &amp; Downie classification) and built emotion shares for each song. We look at how different the emotion mix of K-pop and pop songs is (the emotion distribution gap) and at the role of English lyrics.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with a_c2:
                st.markdown(
                    """
                    <div class="r-card">
                      <h4>Scene analysis <small>(Steps ④–⑥)</small></h4>
                      <p>From the Korean words in the lyrics, we found the scenes songs depict (11 scenes, such as Pain of Breakup (이별의 아픔) and Self-Assertion (자기 주장·당당함)) with TF-IDF + NMF. We look at which scenes' songs grew or shrank and how that changed the emotion distribution gap.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("##### Data")
            ov = m1.get("overview", {})
            n_m = m1.get("n", {}).get("M", len(d1["songs_M"]))
            n_b = m1.get("n", {}).get("B", len(d1["songs_B"]))
            if ov:
                data_summary_df = pd.DataFrame(
                    {
                        "Source": ["Melon year-end chart", "Billboard Year-End Hot 100"],
                        "Total songs": [ov.get("melon", 2000), ov.get("billboard", 2000)],
                        "Foreign pop removed": [ov.get("melon_pop", 0), 0],
                        "Songs without emotion words removed": [ov.get("zero_M", 0), ov.get("zero_B", 0)],
                        "Songs analyzed": [n_m, n_b],
                        "Emotion-word forms found in lyrics": [
                            f"Korean {ov.get('ko_forms', 0)}",
                            f"English {ov.get('en_forms', 0)}",
                        ],
                    }
                )
                st.dataframe(data_summary_df, hide_index=True, use_container_width=True)
            st.markdown(
                f"The analysis covers **{n_m:,}** Melon K-pop songs and **{n_b:,}** Billboard songs. We removed foreign pop songs that charted on Melon and songs with no emotion words at all."
            )

            st.markdown("##### Data resources: preprocessing and dictionaries by analysis")
            dict_view = st.radio(
                "Choose an analysis to see its preprocessing steps together with its data resources:",
                ["Emotion analysis (18 emotions and the emotion dictionary)", "Scene analysis (11 scene categories)"],
                horizontal=True,
            )
            if dict_view.startswith("Emotion"):
                st.markdown(
                    """
1. **Preprocessing:** Split lyrics into Korean morphemes/stems and English words; filtered out non-emotional stopwords and partial negation contexts.
2. **Two corrections:**
   * *Log correction:* Counts per word form become $\\ln(1 + \\text{count})$ so chorus repetition does not let one word dominate a song.
   * *Smoothing ($\\alpha = 2$):* $(\\text{log value} + 2 \\times \\text{mean share}) / (\\text{song total} + 2)$ so songs with very few emotion words do not hit artificial 100% spikes.
3. **Data resource: 18 emotions and the emotion dictionary** (Hu & Downie, 2010):
                    """
                )
                st.dataframe(d1["dict"], hide_index=True, use_container_width=True)
            else:
                st.markdown(
                    """
1. **Preprocessing:** Used all Korean content words from the Melon K-pop lyrics, built a TF-IDF matrix, and extracted 11 latent scenes via Non-negative Matrix Factorization (NMF).
2. **Data resource: 11 scene categories:** Each song is assigned its dominant scene (largest NMF weight across the 11 topics).
                    """
                )
                if d1["sc_songs"] is not None:
                    sc_counts = (
                        d1["sc_songs"]["scene"]
                        .value_counts()
                        .reset_index()
                        .rename(columns={"scene": "Dominant Scene", "count": "Songs (2006–2025)"})
                    )
                    st.dataframe(sc_counts, hide_index=True, use_container_width=True)

        # ---- D1 Tab 2 ----
        with d1_subtabs[1]:
            st.markdown(
                """
                <div class="xp-answer">
                  <div style="font-size:0.8rem; text-transform:uppercase; color:#8B5E3C;">The final insight from this analysis</div>
                  <div style="font-size:1.25rem; margin:4px 0 10px;">Over the past 20 years, K-pop's emotions have moved closer to pop songs.</div>
                  <ul style="font-weight:normal; font-size:1.0rem;">
                    <li><b>Emotion (①–③):</b> It is not that Korean lyrics came to resemble pop songs. The share of <b>English lyrics, whose emotion mix differs from Korean lyrics</b>, grew.</li>
                    <li><b>Scene (④–⑤):</b> Breakup (이별) songs, whose emotions differ most from pop, <b>shrank</b>. Within the same scene, <b>English grew</b>: Self-Assertion (당당함) songs came to sing Gleeful &amp; Confident in English.</li>
                  </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.subheader("Answers from the six sub-topics")
            st.markdown("##### Emotion analysis (Steps ①–③)")
            cf_df = d1["cf"]
            cfa = float(cf_df["actual"].iloc[0] - cf_df["actual"].iloc[-1])
            cff = float(cf_df["actual"].iloc[0] - cf_df["frozen"].iloc[-1])
            eng_share_explain = 100.0 * (cfa - cff) / cfa if cfa != 0 else 72.0

            emo_sum_df = pd.DataFrame(
                {
                    "Step": [
                        "Tab 1 · English lyrics grew",
                        "Steps ①② · Did emotions grow closer?",
                        "Step ③ · Difference between the two languages",
                    ],
                    "Question": [
                        "How much has English grown in Korean songs?",
                        "Did K-pop's emotions move toward Billboard?",
                        "Do English and Korean carry the same emotions?",
                    ],
                    "What we learned": [
                        f"English share of lyrics {eng_ym[0]:.0f}% → {eng_ym[-1]:.0f}%, English share of emotion words {100*engemo_yr[0]:.0f}% → {100*engemo_yr[-1]:.0f}%",
                        f"Distance between the charts fell significantly. K-pop moved, Billboard stayed put. About {eng_share_explain:.0f}% of the narrowed distance is due to the growing English share",
                        "English and Korean lyrics differ in emotion mix (Gleeful 7.5% vs 1.2%). As the mixing ratio changed, the gap narrowed in 10 emotions",
                    ],
                    "Analyses behind it": [
                        "1. Direction & Topic",
                        "Step ①-2 Who moved closer · ②-2 Counterfactual",
                        "Step ③-2 Comparing the two languages · ③-4 Robustness",
                    ],
                }
            )
            st.dataframe(emo_sum_df, hide_index=True, use_container_width=True)

            st.markdown("##### Scene analysis (Steps ④–⑥)")
            sc_sum_df = pd.DataFrame(
                {
                    "Step": [
                        "Step ④ · Breakup (이별) songs shrank",
                        "Step ⑤ · English grew within the same scene",
                        "Step ⑥ · The opposite direction",
                    ],
                    "Question": [
                        "Which scenes' songs shrank or grew, and why did that narrow the gap with pop songs",
                        "What changed within songs of the same scene",
                        "Was there anything that widened the gap with pop songs",
                    ],
                    "What we learned": [
                        "Songs of the 3 Breakup (이별)-related scenes, whose emotions differ most from pop, fell from 47 to 19 out of 100 K-pop emotion words. The shrinking breakup scenes alone cut the gap with pop (2006–10 = 100) by 39 points, but growth of Nature & Scenery (자연·풍경) and others gave some back, so the scene mix change as a whole cut it by 21 points (of the 53 points narrowed)",
                        "More English within the same scene cut the gap with pop by 13 points. Self-Assertion (당당함) songs came to sing Gleeful·Confident more in English (4.5% → 11.7%) than in Korean (12.0% → 6.8%)",
                        "Dreamy rose from 2.4% to 6.8%, passing pop songs (2.9%) and widening the gap by 6 points; half of that came from the Nature & Scenery (자연·풍경) scene",
                    ],
                    "Analyses behind it": [
                        "Introduction · Step ④-1 scene weight · ④-2 gap with pop by scene · ④-3 contribution of scene mix",
                        "Step ⑤-1 English share by scene · ⑤-2 contribution by scene · ⑤-3 the Self-Assertion (당당함) scene",
                        "Step ⑥-1 Dreamy share · ⑥-2 Dreamy contribution by scene",
                    ],
                }
            )
            st.dataframe(sc_sum_df, hide_index=True, use_container_width=True)

            st.subheader("Conclusion")
            st.markdown(
                """
                <div class="r-card">
                  <b>How pop-like have Korean songs become?</b><br>
                  ① English lyrics grew, ② the emotion mix moved toward Billboard accordingly (Billboard stayed put), and ③ because English lyrics differ from Korean lyrics in emotion mix, the gap with Billboard narrowed in 10 emotions as their share grew. The Korean lyrics themselves stayed the same.<br><br>
                  <b>So the relationship between the two charts is closer to ‘grafting’ than to ‘convergence’.</b> K-pop attached English lyrics carrying different emotions from its Korean lyrics, while leaving the Korean lyrics themselves as they were. As a result, a single K-pop song now carries both Billboard's emotions and the emotions of Korean songs.
                </div>
                <div class="r-card">
                  <b>Seen through scenes:</b> Breakup (이별) songs, which had more Sad than pop songs, shrank (④), and within the same scene English grew; the Self-Assertion (당당함) scene is the clearest case (⑤). But not every emotion moved closer. Dreamy actually came to exceed pop songs, and half of that came from Nature &amp; Scenery (자연·풍경) songs (⑥).
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.subheader("Limitations and open questions")
            st.markdown(
                """
- **Emotion (①–③) Open question:** Hopeful and Earnest remain lower than in Billboard even when sung in English. This gap, which language does not explain, is a distinctive trait left in K-pop.
- **Scene (④–⑥) Does not prove causes:** Contributions in the scene analysis are a calculation that splits the narrowed gap. The decline of Breakup (이별) songs and the rise of English happened together in the same period.
- **First vs. last periods:** The scene analysis compared 2006–10 with 2021–25. Chaining in the middle periods gives the same two major factors (scene mix, English share within scenes), but their order of size depends on how the split is done.
- **Dominant scene assignment:** Scenes were found from Korean words and named by the team; each song uses only one dominant scene.
                """
            )

        # ---- D1 Tab 3 ----
        with d1_subtabs[2]:
            proc_topic = st.radio(
                "Select analysis step:",
                [
                    "① Korean songs' emotions are coming to resemble pop songs' emotions",
                    "② The English share is a major pathway linked to emotional change",
                    "③ English lyrics carry different emotions from Korean lyrics",
                    "④–⑥ Scene analysis: Breakup (이별), Self-Assertion (당당함), and Dreamy",
                ],
            )

            if proc_topic.startswith("①"):
                st.markdown("### ① Korean songs' emotions are coming to resemble pop songs' emotions")
                xp_answer(
                    "What we confirmed: The distance between the average emotion mixes of the two charts decreased significantly over 20 years. And the side that moved was K-pop; Billboard stayed put."
                )
                p_a, p_b = st.columns(2)
                with p_a:
                    st.markdown("##### ①-1. Distance between the K-pop average and the Billboard average, by year")
                    fig_conv = px.line(
                        d1["conv_tab"],
                        x="year",
                        y="full",
                        markers=True,
                        labels={"full": "Distance (1 − cosine similarity)", "year": ""},
                    )
                    fig_conv.update_traces(line_color="#e3120b")
                    fig_conv.update_yaxes(rangemode="tozero")
                    st.plotly_chart(fig_conv, use_container_width=True)
                    st.caption("Lower means more similar emotion mixes.")
                with p_b:
                    st.markdown("##### ①-2. Who moved closer: Distance to the other chart's 20-year average")
                    mv = d1["moved_tab"]
                    fig_mov = go.Figure()
                    fig_mov.add_trace(
                        go.Scatter(x=mv["year"], y=mv["K"], mode="lines+markers", name="K-pop → Billboard 20-yr average", line=dict(color="#e3120b"))
                    )
                    fig_mov.add_trace(
                        go.Scatter(x=mv["year"], y=mv["B"], mode="lines+markers", name="Billboard → K-pop 20-yr average", line=dict(color="#2e6f8e"))
                    )
                    fig_mov.update_yaxes(title="Distance (1 − cosine similarity)", rangemode="tozero")
                    st.plotly_chart(fig_mov, use_container_width=True)
                    st.caption("Red: K-pop moved closer; Blue: Billboard stayed put.")

            elif proc_topic.startswith("②"):
                st.markdown("### ② The English share is a major pathway linked to emotional change")
                xp_answer(
                    f"What we confirmed: The English share acts as a mediator explaining the relationship between time and emotion mix. When we set only the mixing ratio back to its 2006–2010 level ({100*m1['cf_s0']:.0f}%), about {eng_share_explain:.0f}% of the distance narrowed over 20 years turned out to come from the growing share of English."
                )
                with st.expander("How statement 2 was derived: Spearman correlation by English share bucket"):
                    st.dataframe(d1["engbuck"], hide_index=True, use_container_width=True)

                st.markdown("##### ②-2. What if the English share had not grown?")
                cf_df = d1["cf"]
                c_cf1, c_cf2 = st.columns([7, 5])
                with c_cf1:
                    fig_cf = go.Figure()
                    fig_cf.add_trace(
                        go.Bar(
                            x=cf_df["period"],
                            y=cf_df["actual"],
                            name="Actual",
                            marker_color="#e3120b",
                            text=[f"{v:.3f}" for v in cf_df["actual"]],
                            textposition="outside",
                        )
                    )
                    fig_cf.add_trace(
                        go.Bar(
                            x=cf_df["period"],
                            y=cf_df["frozen"],
                            name=f"If the English share were fixed at {100*m1['cf_s0']:.0f}%",
                            marker_color="#A8B5BF",
                            text=[f"{v:.3f}" for v in cf_df["frozen"]],
                            textposition="outside",
                        )
                    )
                    fig_cf.update_layout(barmode="group", yaxis_title="Distance to Billboard", height=360)
                    st.plotly_chart(fig_cf, use_container_width=True)
                with c_cf2:
                    st.dataframe(cf_df, hide_index=True, use_container_width=True)
                    st.info(
                        f"In reality, the distance went from **{cf_df['actual'].iloc[0]:.3f} → {cf_df['actual'].iloc[-1]:.3f}**, narrowing by {cfa:.3f}. "
                        f"If the English share had stayed at {100*m1['cf_s0']:.0f}%, it would have narrowed by only {cff:.3f}. "
                        f"**About {eng_share_explain:.0f}% of the narrowed distance came from the growing English share.**"
                    )

            elif proc_topic.startswith("③"):
                st.markdown("### ③ English lyrics carry different emotions from Korean lyrics")
                xp_answer(
                    "What we confirmed: K-pop's English lyrics and Korean lyrics have different emotion mixes. Gleeful is 7.5% in the English part but 1.2% in the Korean part; conversely, Glad is 8.5% in Korean but 2.2% in English."
                )

                st.markdown("##### ③-1. English share of K-pop emotion words (by emotion)")
                em_share_dict = m1.get("engemo", {}).get("share", {})
                if em_share_dict:
                    em_s_df = pd.DataFrame({"Emotion": list(em_share_dict.keys()), "Share": list(em_share_dict.values())}).sort_values("Share")
                    tot_en_emo = float(m1.get("engemo", {}).get("total", 0.25))
                    fig_es = go.Figure(
                        go.Bar(
                            x=100.0 * em_s_df["Share"],
                            y=em_s_df["Emotion"],
                            orientation="h",
                            marker_color=["#e3120b" if v > tot_en_emo else "#A8B5BF" for v in em_s_df["Share"]],
                            text=[f"{100*v:.1f}%" for v in em_s_df["Share"]],
                            textposition="outside",
                        )
                    )
                    fig_es.add_vline(x=100.0 * tot_en_emo, line_dash="dash", annotation_text=f"All 18 emotions ({100*tot_en_emo:.1f}%)")
                    fig_es.update_layout(xaxis_title="English share among that emotion's words (%)", height=480)
                    st.plotly_chart(fig_es, use_container_width=True)

                st.markdown("##### ③-2. Comparing three emotion mixes (Stacked Band Chart)")
                def7 = [e for e in ["Romantic", "Gleeful", "Confident", "Hopeful", "Mournful", "Sad", "Brooding"] if e in EMO]
                picked_emos = st.multiselect("Click emotions to show (unselected are grouped as 'Other'):", EMO, default=def7)
                drop_rom = st.checkbox("Remove Romantic entirely and recompute the rest to 100%", value=False)
                if picked_emos:
                    P_mat = d1["engemo_prof"].copy()
                    if drop_rom and "Romantic" in P_mat.columns:
                        P_mat = P_mat.drop(columns=["Romantic"])
                        P_mat = P_mat.div(P_mat.sum(axis=1), axis=0)
                    valid_pick = [e for e in picked_emos if e in P_mat.columns]
                    rest_cols = [c for c in P_mat.columns if c not in valid_pick]
                    band_rows = [("bb", "Billboard"), ("en", "K-pop English part"), ("ko", "K-pop Korean part")]
                    fig_band = go.Figure()
                    for e_nm in valid_pick:
                        y_lbls = [disp for code, disp in band_rows if code in P_mat.index]
                        x_vals = [100.0 * float(P_mat.loc[code, e_nm]) for code, _ in band_rows if code in P_mat.index]
                        fig_band.add_trace(
                            go.Bar(
                                y=y_lbls,
                                x=x_vals,
                                name=e_nm,
                                orientation="h",
                                marker_color=EPAL_MAP.get(e_nm, "#888"),
                                text=[f"{v:.1f}%" if v >= 5.5 else "" for v in x_vals],
                                textposition="inside",
                            )
                        )
                    if rest_cols:
                        y_lbls = [disp for code, disp in band_rows if code in P_mat.index]
                        x_rest = [100.0 * float(P_mat.loc[code, rest_cols].sum()) for code, _ in band_rows if code in P_mat.index]
                        fig_band.add_trace(
                            go.Bar(
                                y=y_lbls,
                                x=x_rest,
                                name="Other",
                                orientation="h",
                                marker_color="#DDDAD2",
                                text=[f"{v:.1f}%" if v >= 5.5 else "" for v in x_rest],
                                textposition="inside",
                            )
                        )
                    fig_band.update_layout(barmode="stack", xaxis_title="Share (%)", xaxis_range=[0, 100], height=340)
                    st.plotly_chart(fig_band, use_container_width=True)

                st.markdown("##### Which emotions moved as the English share grew (2021–2025)")
                st.dataframe(d1["cfemo"], hide_index=True, use_container_width=True)

                st.markdown("##### ③-4. Robustness check: is it just because of ‘love’?")
                rob = m1.get("robust", {})
                if rob:
                    rob_rows = []
                    for key_r, lbl_r in [
                        ("base", "Original 18 emotions"),
                        ("nolove", "Excluding love/사랑"),
                        ("norom", "Excluding the Romantic emotion"),
                    ]:
                        if key_r in rob:
                            rob_rows.append(
                                {
                                    "Calculation": lbl_r,
                                    "Distance change per decade": f"{rob[key_r]['tr']['slope']:.3f}",
                                    "p-value": f"{rob[key_r]['tr']['p']:.4f}",
                                    "English-part distance": f"{rob[key_r]['en']:.3f}",
                                    "Korean-part distance": f"{rob[key_r]['ko']:.3f}",
                                }
                            )
                    if rob_rows:
                        st.dataframe(pd.DataFrame(rob_rows), hide_index=True, use_container_width=True)

            else:
                st.markdown("### ④–⑥ Scene analysis: splitting the narrowed gap into four parts")
                st.markdown(
                    """
- **Step ④ · Breakup (이별) songs shrank:** Songs of the 3 Breakup-related scenes fell from 47 to 19 out of 100 K-pop emotion words, cutting the gap with pop (2006–10 = 100) by 39 points (net −21 points after accounting for Nature & Scenery growth).
- **Step ⑤ · English grew within the same scene:** Self-Assertion (당당함) songs shifted from Korean to English, expressing Gleeful & Confident more in English (4.5% → 11.7%) than in Korean (12.0% → 6.8%), cutting the gap by another 13 points.
- **Step ⑥ · The opposite direction:** Dreamy rose from 2.4% to 6.8%, passing pop songs (2.9%) and widening the gap by 6 points; half of that came from the Nature & Scenery (자연·풍경) scene.
                    """
                )

        # ---- D1 Tab 4: Recommendations ----
        with d1_subtabs[3]:
            rec_feature = st.radio(
                "Choose a recommendation feature:",
                [
                    "Feature 1 · Find by scene and emotion",
                    "Feature 2 · Find by a pop song you like",
                ],
                horizontal=True,
            )

            if rec_feature.startswith("Feature 1"):
                st.subheader("K-pop TOP 5 picked by scene and emotion")
                if d1["sc_songs"] is None:
                    st.warning("Scene song data (`sc_songs.csv`) not found in cache.")
                else:
                    sc_df = d1["sc_songs"]
                    scenes = sorted(sc_df["scene"].dropna().unique().tolist())
                    sc_c1, sc_c2, sc_c3 = st.columns(3)
                    chosen_scene = sc_c1.selectbox("① Scene in the song", scenes)
                    chosen_emo = sc_c2.selectbox(
                        "② Emotion you want to feel",
                        EMO,
                        index=EMO.index("Sad") if "Sad" in EMO else 0,
                    )
                    eng_rng = sc_c3.slider("③ English share of lyrics (%)", 0, 100, (0, 100), step=5)

                    all_scene_songs = sc_df[sc_df["scene"] == chosen_scene]
                    pool = all_scene_songs[
                        (all_scene_songs["eng_pct"] >= eng_rng[0])
                        & (all_scene_songs["eng_pct"] <= eng_rng[1])
                    ].sort_values(chosen_emo, ascending=False)

                    st.info(
                        f"**{chosen_scene} × {chosen_emo}** · {len(pool)} candidates (of {len(all_scene_songs)} songs in this scene) · English share {eng_rng[0]}–{eng_rng[1]}%"
                    )

                    if pool.empty:
                        st.warning("No candidate songs in this English-share range. Try widening the range.")
                    else:
                        top5_f1 = pool.head(5).copy()
                        if 100.0 * top5_f1[chosen_emo].mean() < 10.0:
                            st.warning(
                                f"⚠ Songs strong in {chosen_emo} are rare in this scene (TOP 5 average {100*top5_f1[chosen_emo].mean():.1f}%). Try another emotion."
                            )
                        disp_f1 = pd.DataFrame(
                            {
                                "Rank": range(1, len(top5_f1) + 1),
                                "Title": top5_f1["title"],
                                "Artist": top5_f1["artist"],
                                "Year": top5_f1["year"].astype(int),
                                "Scene": top5_f1["scene"],
                                f"{chosen_emo} Share": [f"{100*v:.1f}%" for v in top5_f1[chosen_emo]],
                                "English Share": [f"{v:.0f}%" for v in top5_f1["eng_pct"]],
                            }
                        )
                        st.dataframe(disp_f1, hide_index=True, use_container_width=True)

                        # Scatter map of candidates
                        fig_f1 = go.Figure()
                        fig_f1.add_trace(
                            go.Scatter(
                                x=all_scene_songs["eng_pct"],
                                y=100.0 * all_scene_songs[chosen_emo],
                                mode="markers",
                                name="Scene candidates",
                                marker=dict(color="#A8B5BF", size=7, opacity=0.6),
                                text=[f"{t} – {a}" for t, a in zip(all_scene_songs["title"], all_scene_songs["artist"])],
                            )
                        )
                        fig_f1.add_trace(
                            go.Scatter(
                                x=top5_f1["eng_pct"],
                                y=100.0 * top5_f1[chosen_emo],
                                mode="markers+text",
                                name="TOP 5",
                                text=[f"#{r}" for r in range(1, len(top5_f1) + 1)],
                                textposition="top center",
                                marker=dict(color="#e3120b", size=12),
                            )
                        )
                        fig_f1.add_hline(
                            y=100.0 * sc_df[chosen_emo].mean(),
                            line_dash="dash",
                            annotation_text="K-pop average",
                        )
                        fig_f1.update_layout(
                            title="Where does my TOP 5 sit among the candidates?",
                            xaxis_title="English share of lyrics (%)",
                            yaxis_title=f"{chosen_emo} share (%)",
                            height=380,
                        )
                        st.plotly_chart(fig_f1, use_container_width=True)

            else:
                st.subheader("The 5 K-pop songs most similar in emotion to the Billboard song")
                SB = d1["songs_B"]
                SM = d1["songs_M"]
                QB = SB[EMO].values
                CM = SM[EMO].values
                enM = d1["enM"]
                koM = d1["koM"]

                bmode = st.radio(
                    "How to find a Billboard song:",
                    ["Search by song title", "Find by artist's first letter", "Pick from examples"],
                    horizontal=True,
                )
                song_labels = [f"{t} – {a} ({int(y)})" for t, a, y in zip(SB["title"], SB["artist"], SB["year"])]
                sel_idx = 0

                if bmode == "Search by song title":
                    sel_idx = st.selectbox("Enter a song title:", range(len(song_labels)), format_func=lambda i: song_labels[i])
                elif bmode == "Find by artist's first letter":
                    letters = [chr(c) for c in range(ord("A"), ord("Z") + 1)] + ["Other"]
                    chosen_l = st.selectbox("1) First letter of artist:", letters)
                    initials = SB["artist"].astype(str).str[0].str.upper()
                    if chosen_l == "Other":
                        mask_l = ~initials.isin([chr(c) for c in range(ord("A"), ord("Z") + 1)])
                    else:
                        mask_l = initials == chosen_l
                    artists_l = sorted(SB.loc[mask_l, "artist"].unique().tolist(), key=str.lower)
                    if artists_l:
                        chosen_art = st.selectbox("2) Choose an artist:", artists_l)
                        art_rows = SB.index[SB["artist"] == chosen_art].tolist()
                        sel_idx = st.selectbox("3) Choose a song:", art_rows, format_func=lambda i: song_labels[i])
                else:
                    ex_titles = ["Someone Like You", "Happy", "Uptown Funk", "Shape of You"]
                    chosen_ex = st.radio("Popular picks:", ex_titles, horizontal=True)
                    matches_ex = SB.index[SB["title"] == chosen_ex].tolist()
                    sel_idx = matches_ex[0] if matches_ex else 0

                p = QB[sel_idx]
                op = np.argsort(-p)
                top_emo_idx = int(op[0])
                sim = (CM @ p) / (np.linalg.norm(CM, axis=1) * np.linalg.norm(p))
                cand = np.where(np.argmax(CM, axis=1) == top_emo_idx)[0]
                picks = cand[np.argsort(-sim[cand])[:5]].tolist()
                fb_flags = [False] * len(picks)
                if len(picks) < 5:
                    others = [i for i in np.argsort(-sim) if i not in cand][: 5 - len(picks)]
                    picks.extend(others)
                    fb_flags.extend([True] * len(others))

                st.info(
                    f"**Selected:** {song_labels[sel_idx]} · Top emotion **{EMO[op[0]]}** ({100*p[op[0]]:.0f}%) · "
                    f"2nd **{EMO[op[1]]}** ({100*p[op[1]]:.0f}%) · 3rd **{EMO[op[2]]}** ({100*p[op[2]]:.0f}%) · "
                    f"Matching K-pop candidates: **{len(cand)} / {len(SM)}**"
                )

                rec_rows = []
                en_shares_rec = []
                for rank_i, (j, is_fb) in enumerate(zip(picks, fb_flags), start=1):
                    q_song = CM[j]
                    oq = np.argsort(-q_song)
                    dj = int(np.argmax(np.abs(q_song - p)))
                    diff_v = q_song[dj] - p[dj]
                    w_en = float(enM[j] @ p)
                    w_ko = float(koM[j] @ p)
                    en_contrib = 100.0 * w_en / (w_en + w_ko) if (w_en + w_ko) > 0 else 0.0
                    en_shares_rec.append(en_contrib / 100.0)
                    why_str = (
                        f"Same top emotion {EMO[op[0]]} (Billboard {100*p[op[0]]:.0f}% · song {100*q_song[op[0]]:.0f}%). "
                        if not is_fb
                        else f"Fallback top emotion ({EMO[oq[0]]}). "
                    ) + f"Biggest diff: {EMO[dj]} ({abs(diff_v)*100:.0f}%p {'more' if diff_v > 0 else 'less'})"
                    rec_rows.append(
                        {
                            "Rank": rank_i,
                            "Title": SM["title"].iloc[j],
                            "Artist": SM["artist"].iloc[j],
                            "Year": int(SM["year"].iloc[j]),
                            "Similarity": f"{100*sim[j]:.1f}%",
                            "From English Lyrics": f"{en_contrib:.0f}%",
                            "Why it matched": why_str,
                        }
                    )
                st.dataframe(pd.DataFrame(rec_rows), hide_index=True, use_container_width=True)

                s1, s2 = st.columns([5, 7])
                with s1:
                    st.markdown("##### Step 1 · Emotion mix of chosen Billboard song (top 6)")
                    top6_b = op[:6][::-1]
                    fig_r1 = go.Figure(
                        go.Bar(
                            x=[100 * p[idx] for idx in top6_b],
                            y=[EMO[idx] for idx in top6_b],
                            orientation="h",
                            marker_color="#2e6f8e",
                            text=[f"{100*p[idx]:.1f}%" for idx in top6_b],
                            textposition="outside",
                        )
                    )
                    fig_r1.update_layout(xaxis_title="Share (%)", height=280)
                    st.plotly_chart(fig_r1, use_container_width=True)
                with s2:
                    st.markdown("##### Which language does the similarity of the 5 recommendations come from?")
                    labels_5 = [f"{k+1}. {SM['title'].iloc[j]}" for k, j in enumerate(picks)][::-1]
                    sim_5 = [100.0 * sim[j] for j in picks][::-1]
                    ens_5 = en_shares_rec[::-1]
                    fig_rl = go.Figure()
                    fig_rl.add_trace(
                        go.Bar(
                            y=labels_5,
                            x=[s * e for s, e in zip(sim_5, ens_5)],
                            name="Part from English lyrics",
                            orientation="h",
                            marker_color="#e3120b",
                        )
                    )
                    fig_rl.add_trace(
                        go.Bar(
                            y=labels_5,
                            x=[s * (1.0 - e) for s, e in zip(sim_5, ens_5)],
                            name="Part from Korean lyrics",
                            orientation="h",
                            marker_color="#f0b4b0",
                        )
                    )
                    fig_rl.update_layout(barmode="stack", xaxis_title="Cosine Similarity (%)", height=280)
                    st.plotly_chart(fig_rl, use_container_width=True)

        # ---- D1 Tab 5: Appendix ----
        with d1_subtabs[4]:
            st.subheader("Appendix: Validating Recommendation Coverage Across Billboard Songs")
            c_ap1, c_ap2 = st.columns(2)
            with c_ap1:
                cov_df = d1["link_cov"]
                cov10 = cov_df[cov_df["n"] >= 10].sort_values("ratio", ascending=True)
                fig_cov = go.Figure()
                fig_cov.add_trace(
                    go.Scatter(x=cov10["bb"], y=cov10["emotion"], mode="markers", name="Among Billboard", marker=dict(color="#2e6f8e", size=10))
                )
                fig_cov.add_trace(
                    go.Scatter(x=cov10["melon"], y=cov10["emotion"], mode="markers", name="To Melon K-pop", marker=dict(color="#e3120b", size=10))
                )
                fig_cov.update_layout(
                    title="Average distance to 5 nearest songs by top emotion",
                    xaxis_title="Distance",
                    height=440,
                )
                st.plotly_chart(fig_cov, use_container_width=True)
            with c_ap2:
                eng_link_df = d1["link_eng"]
                fig_le = px.bar(
                    eng_link_df,
                    x="rate",
                    y="group",
                    orientation="h",
                    title="Avg recommendations per Melon song by English-share range",
                    labels={"rate": "Avg recommendations per song", "group": ""},
                )
                fig_le.update_traces(marker_color="#e3120b")
                fig_le.update_layout(height=320)
                st.plotly_chart(fig_le, use_container_width=True)
                st.info(
                    "K-pop songs with more English are recommended much more often, confirming that English lyrics act as the emotional bridge between the two charts."
                )


# ==============================================================================
# TAB 3: DATA 2 (INCHEON AIRPORT ROUTES)
# ==============================================================================
with main_tabs[2]:
    st.markdown(
        '<div class="d2-title">Passengers drop in the quiet months. Do airlines cut flights, and if not, who fills the seats?</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="d2-subtitle"><b>How the tabs build on each other:</b> '
        "① Some regions have clear quiet months every year → ② some airlines keep flying anyway → "
        "③ so who sits in their seats in those months? → ④ we check whether something else could explain it → ⑤ what airlines can do.</div>",
        unsafe_allow_html=True,
    )
    with st.expander("About the data"):
        st.markdown(
            """
- **Source:** [인천국제공항공사_항공사별 노선별 운송실적 (Public Data Portal, 2026-07-07)](https://www.data.go.kr/data/15062056/fileData.do#/tab-layer-file-05). Monthly CSV files organized from January 2018 to December 2025 (flight counts in tab 2 also use January–June 2026).
- **Cleaning (`prepare_data2_routes.R`):** Kept scheduled international passenger flights only (charter and cargo removed), standardized airline names, and summed arrivals and departures.
- **Local passengers:** Incheon is where their trip starts or ends (Korean or foreign, paid + free). **Transfer passengers:** Incheon is only a stop on the way; they fly in and change to another flight.
- **Flights** are recorded only from January 2025, so tabs 2 and 3 use 2025. Passenger numbers go back to 2018, so tabs 1 and 4 use several years.
- **Years left out:** 2020–2022 (COVID) and 2023 (recovery year) in tab 1; Japan 2019 too, because of the boycott.
- **Per day:** Tab 1 uses passengers per day, so February is not low just because it is short.
- **Airline types:** Korean LCC (Jeju Air, Jin Air, T'way, Air Premia, ...), Korean full-service (Korean Air, Asiana), Foreign airlines (all others).
            """
        )

    d2 = load_data2_bundle()
    d2_tabs = st.tabs(
        [
            "1. Demand moves with the seasons",
            "2. Do flights follow demand?",
            "3. Transfer passengers fill the gap",
            "4. Can we trust it?",
            "5. Key insights",
        ]
    )

    # ---- D2 Tab 1 ----
    with d2_tabs[0]:
        d2_question("Which months are busy and which are quiet, and do they come back every year?")
        st.markdown("##### How much busier or quieter each month is than an average month")
        avg_df = d2["d2_demand_avg"]
        z_mat = np.zeros((len(D2_REGIONS), 12))
        rng_mat = [[""] * 12 for _ in range(len(D2_REGIONS))]
        for r_i, reg in enumerate(D2_REGIONS):
            sub = avg_df[avg_df["region"] == reg].sort_values("month")
            z_mat[r_i, :] = 100.0 * (sub["idx"].values - 1.0)
            for m_i, (_, row_m) in enumerate(sub.iterrows()):
                rng_mat[r_i][m_i] = f"{100*(row_m['lo']-1):+.0f}% to {100*(row_m['hi']-1):+.0f}%"

        lim = float(np.max(np.abs(z_mat)))
        fig_heat = go.Figure(
            data=go.Heatmap(
                z=z_mat,
                x=MONTH_ABB,
                y=D2_REGIONS,
                zmin=-lim,
                zmax=lim,
                colorscale=[[0, "#457B9D"], [0.5, "#FFFFFF"], [1, "#E76F51"]],
                text=[[f"{v:+.0f}%" if round(v) != 0 else "0%" for v in row] for row in z_mat],
                texttemplate="%{text}",
                customdata=rng_mat,
                colorbar=dict(title="vs average<br>month", ticksuffix="%"),
                hovertemplate="%{y}, %{x}: %{text} vs an average month<br>range over the years: %{customdata}<extra></extra>",
            )
        )
        fig_heat.update_layout(yaxis=dict(autorange="reversed"), height=330)
        st.plotly_chart(fig_heat, use_container_width=True)
        xp_reading(
            """
            <ul>
              <li>Each cell = passengers per day in that month compared with an average month of the year. <b>Orange = busier</b> (e.g. +17% = 17% more passengers than usual), <b>blue = quieter</b>, white = average. Average of the normal years 2018, 2019, 2024 and 2025.</li>
              <li><b>Passengers here = local passengers:</b> Incheon is where their trip starts or ends (Korean or foreign). Transfer passengers are not counted in this tab; they come back in tab 3.</li>
            </ul>
            """
        )

        st.markdown("##### Busy and quiet months at a glance")
        s_df = d2["d2_season"]
        st.dataframe(
            pd.DataFrame(
                {
                    "Region": s_df["region"],
                    "Busy months (+10% or more)": [
                        "None: steady all year" if b == "none" else f"{b} (peak {MONTH_ABB[pk-1]} {100*pp:+.0f}%)"
                        for b, pk, pp in zip(s_df["busy"], s_df["peak"], s_df["peak_pct"])
                    ],
                    "Quiet months (−10% or less)": [
                        "None: steady all year" if q == "none" else f"{q} (lowest {MONTH_ABB[lw-1]} {100*lp:+.0f}%)"
                        for q, lw, lp in zip(s_df["quiet"], s_df["low"], s_df["low_pct"])
                    ],
                    "Busiest ÷ quietest": [f"{v:.2f}×" for v in s_df["ratio"]],
                }
            ),
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            "Busy = at least 10% more passengers per day than an average month; quiet = at least 10% fewer. Southeast Asia is the other way round: busy in the Korean winter, quiet in May."
        )

        jp_row = s_df[s_df["region"] == "Japan"].iloc[0]
        ne_row = s_df[s_df["region"] == "Northeast Asia"].iloc[0]
        d2_why(
            f"<b>Why Japan and Northeast Asia have no busy or quiet months:</b> people fly there in similar numbers in every season. "
            f"No month is even 10% above or below the average (Japan: between {100*jp_row['low_pct']:+.0f}% and {100*jp_row['peak_pct']:+.0f}%; "
            f"Northeast Asia: between {100*ne_row['low_pct']:+.0f}% and {100*ne_row['peak_pct']:+.0f}%), so their year cannot be split into a busy season and a quiet season."
        )

        st.markdown("##### How big is the season?")
        fig_ratio = go.Figure(
            go.Bar(
                x=s_df["ratio"],
                y=s_df["region"],
                orientation="h",
                marker_color=["#E76F51" if v >= 1.4 else "#C9D3DA" for v in s_df["ratio"]],
                text=[f"{v:.2f}×" for v in s_df["ratio"]],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig_ratio.update_layout(
            xaxis=dict(title="Busiest month ÷ quietest month (passengers per day)", range=[1, 1.55], ticksuffix="×"),
            yaxis=dict(categoryorder="array", categoryarray=s_df["region"].tolist()[::-1]),
            height=300,
        )
        st.plotly_chart(fig_ratio, use_container_width=True)
        am_row = s_df[s_df["region"] == "Americas"].iloc[0]
        eu_row = s_df[s_df["region"] == "Europe"].iloc[0]
        xp_reading(
            f"""
            <ul>
              <li>Passengers per day in the <b>busiest month ÷ the quietest month</b>. 1.43× = the busiest month has 43% more passengers per day than the quietest one; 1.00× = no season.</li>
              <li>Europe ({eu_row['ratio']:.2f}×) and the Americas ({am_row['ratio']:.2f}×) have the biggest season in our data: their gap between the busiest and quietest month is almost three times Japan's ({jp_row['ratio']:.2f}×).</li>
            </ul>
            """
        )

        st.markdown("##### Does the season come back every year?")
        d2_why(
            "<b>Why we check this:</b> airlines can only plan for seasons that repeat. If the quiet months come at the same time every year, an airline that keeps its full schedule in those months is making a choice, not being surprised."
        )
        fig_rep = go.Figure(
            go.Bar(
                x=s_df["r"],
                y=s_df["region"],
                orientation="h",
                marker_color=["#2A9D8F" if rat >= 1.25 else "#C9D3DA" for rat in s_df["ratio"]],
                text=[f"{v:.2f}" for v in s_df["r"]],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig_rep.update_layout(
            xaxis=dict(title="Same pattern every year? (1.0 = identical)", range=[0, 1.12]),
            yaxis=dict(categoryorder="array", categoryarray=s_df["region"].tolist()[::-1]),
            height=300,
        )
        st.plotly_chart(fig_rep, use_container_width=True)
        big_s = s_df[s_df["ratio"] >= 1.25]
        xp_reading(
            f"""
            <ul>
              <li>We compared the 12-month pattern of every pair of normal years (2018, 2019, 2024, 2025). <b>1.0 = exactly the same pattern every year</b>, 0 = no relation between years.</li>
              <li>Yes, where there is a season: in the {len(big_s)} regions with clear busy and quiet months ({', '.join(big_s['region'])}) the pattern is almost the same every year ({big_s['r'].min():.2f}–{big_s['r'].max():.2f}). Japan ({jp_row['r']:.2f}) and Northeast Asia ({ne_row['r']:.2f}) are lower because they have almost no season to repeat.</li>
            </ul>
            """
        )
        d2_why(
            f"<b>Why we focus on the Americas next:</b> the question 'what happens to the planes in the quiet months?' only matters where there are clear quiet months. "
            f"The Americas have a big season ({am_row['ratio']:.2f}×) that comes back every year ({am_row['r']:.2f}), with January–March down to {100*am_row['low_pct']:+.0f}%, and Korean full-service airlines fly {100*d2['am_fsc_flight_share']:.0f}% of the flights there."
        )
        xp_learned(
            "<b>The Americas and Europe have the biggest season in our data (busiest month about 1.4× the quietest), and it comes back every year;</b> "
            "Japan and Northeast Asia have similar demand in every season, with no real busy or quiet month. So the question 'what happens to the planes in the quiet months?' matters most on the Americas routes, and the next tabs focus there."
        )

    # ---- D2 Tab 2 ----
    with d2_tabs[1]:
        d2_question("When passengers go up and down, do airlines add and cut flights?")
        d2_why(
            "<b>What we can and cannot see:</b> we count <b>flights</b>, not seats. An airline could also keep its flights and switch to a smaller plane in the quiet months, and that would not show here. So 'does not follow demand' below means 'does not change the number of flights'."
        )
        st.markdown("##### First: why we split airlines into three types")
        st.write(
            "Tab 1 looked at whole regions. But airlines work in different ways, so they may react to the quiet months differently. The clearest difference in our data is how many of their passengers only change planes at Incheon:"
        )
        t_df = d2["d2_transfer_type"]
        fig_type = px.bar(
            t_df,
            x="region",
            y=100.0 * t_df["share"],
            color="carrier",
            barmode="group",
            color_discrete_map=D2_CARRIER_COLORS,
            category_orders={"region": D2_REGIONS, "carrier": D2_CARRIERS},
            labels={"region": "", "y": "Passengers who transfer at Incheon (%)"},
            text_auto=".0f",
        )
        fig_type.update_layout(height=340)
        st.plotly_chart(fig_type, use_container_width=True)

        t_all = d2["d2_transfer_all"].set_index("carrier")["share"]
        am_t = t_df[t_df["region"] == "Americas"]
        am_t_str = ", ".join(f"{r['carrier']} {100*r['share']:.0f}%" for _, r in am_t.iterrows())
        xp_reading(
            f"""
            <ul>
              <li>Share of passengers who change planes at Incheon, 2025 (groups with 2,000+ flights).</li>
              <li>All routes in 2025: {100*t_all['Korean full-service']:.0f}% of passengers transfer on Korean full-service airlines, {100*t_all['Foreign airlines']:.0f}% on foreign airlines and only {100*t_all['Korean LCC']:.0f}% on Korean LCCs. On the Americas routes: {am_t_str}.</li>
              <li>So from here on we compare Korean LCCs, Korean full-service airlines and foreign airlines separately. Keep the transfer share in mind: it becomes the key in tab 3.</li>
            </ul>
            """
        )

        st.markdown("##### LCCs change flights with demand; full-service flights to the Americas stay flat (2025)")
        rm25 = d2["d2_rm25"]
        group_opts = [
            "Korean LCC (all regions)",
            "Korean full-service (all regions)",
            "Foreign airlines (all regions)",
            "Korean full-service, Americas",
        ]
        sel_groups = st.multiselect(
            "Select airline groups to plot:",
            group_opts,
            default=["Korean LCC (all regions)", "Korean full-service, Americas"],
        )
        grp_colors = {
            "Korean LCC (all regions)": "#E76F51",
            "Korean full-service (all regions)": "#264653",
            "Foreign airlines (all regions)": "#A8B5BF",
            "Korean full-service, Americas": "#457B9D",
        }
        fig_sc = go.Figure()
        xr = np.array([0.4, 2.5])
        fig_sc.add_trace(go.Scatter(x=xr, y=xr, mode="lines", name="Follows fully (1.0)", line=dict(color="gray", dash="dash")))
        fig_sc.add_trace(go.Scatter(x=xr, y=[1, 1], mode="lines", name="No change (0)", line=dict(color="lightgray", dash="dot")))
        for g in sel_groups:
            if g == "Korean full-service, Americas":
                sub = rm25[(rm25["carrier"] == "Korean full-service") & (rm25["region"] == "Americas")]
            else:
                c_name = g.replace(" (all regions)", "")
                sub = rm25[rm25["carrier"] == c_name]
            a, b = ols_slope_log(sub)
            xs = np.geomspace(sub["pax_idx"].min(), sub["pax_idx"].max(), 30)
            fig_sc.add_trace(
                go.Scattergl(
                    x=sub["pax_idx"],
                    y=sub["fl_idx"],
                    mode="markers",
                    name=g,
                    marker=dict(color=grp_colors[g], size=5 if len(sub) > 500 else 8, opacity=0.3 if len(sub) > 500 else 0.85),
                    text=[
                        f"{al} → {ap}, {MONTH_ABB[m-1]} {y}<br>passengers {pi:.2f}, flights {fi:.2f}"
                        for al, ap, m, y, pi, fi in zip(sub["airline"], sub["airport"], sub["month"], sub["year"], sub["pax_idx"], sub["fl_idx"])
                    ],
                    hoverinfo="text",
                )
            )
            fig_sc.add_trace(
                go.Scatter(
                    x=xs,
                    y=np.exp(a) * (xs**b),
                    mode="lines",
                    name=f"{g}: {b:.2f}",
                    line=dict(color=grp_colors[g], width=4),
                )
            )
        fig_sc.update_xaxes(type="log", title="Passengers (1 = the route's average month)")
        fig_sc.update_yaxes(type="log", title="Flights (1 = the route's average month)")
        fig_sc.update_layout(height=460, legend=dict(orientation="h", y=-0.18))
        st.plotly_chart(fig_sc, use_container_width=True)

        resp_lcc = ols_slope_log(rm25[rm25["carrier"] == "Korean LCC"])[1]
        resp_fsc_am = ols_slope_log(rm25[(rm25["carrier"] == "Korean full-service") & (rm25["region"] == "Americas")])[1]
        xp_reading(
            f"""
            <ul>
              <li>One dot = one route in one month of 2025. Right = more passengers than the route's average month; up = more flights.</li>
              <li><b>Diagonal:</b> flights follow passengers fully (response 1.0). <b>Flat line:</b> the same flights every month (response 0). The colored line is fitted to the dots; its slope is the supply response.</li>
              <li>Korean LCCs: when passengers rise 10%, flights rise about {10*resp_lcc:.0f}% (response {resp_lcc:.2f}), so the dots follow the diagonal. Korean full-service to the Americas: flights rise only about {10*resp_fsc_am:.0f}% ({resp_fsc_am:.2f}), so the dots lie almost flat.</li>
            </ul>
            """
        )

        with st.expander("Is it the airline type or the region? Same region, different airline types"):
            st.write(
                "LCCs fly mostly short routes in Asia and full-service airlines many long routes, so we compare them inside the same region (– = fewer than 100 route-months):"
            )
            st.dataframe(d2["d2_region_table"], hide_index=True, use_container_width=True)

        xp_learned(
            "<b>Korean LCCs change their number of flights with the seasons; Korean full-service airlines to the Americas hardly do.</b> "
            "But their local passengers still fall by about 20% in the quiet months (February 2025: −22%, flights only −8%). "
            "Same flights, fewer passengers: shouldn't each flight carry far fewer passengers in January–March? Tab 3 checks."
        )

    # ---- D2 Tab 3 ----
    with d2_tabs[2]:
        d2_question("Americas routes: same flights, fewer local passengers in the quiet months. Are the planes emptier, and if not, who fills the seats?")
        d2_why(
            "<b>Why the Americas and January–March:</b> tab 1 showed that the Americas have the clearest quiet season, and it is always <b>January–March</b> (13–19% fewer local passengers than an average month). So this tab looks at the Americas only and compares the three airline types there."
        )
        st.markdown("##### Every year, January–March on the Americas routes: how big is the drop without and with transfer passengers?")
        tot_df = d2["d2_total_all"]
        am_sub = tot_df[tot_df["region"] == "Americas"]
        ord_c = ["Korean full-service", "Foreign airlines", "Korean LCC"]
        fig_am = make_subplots(rows=1, cols=3, shared_yaxes=True, subplot_titles=[f"<b>{c}</b>" for c in ord_c])
        for c_i, c_name in enumerate(ord_c):
            row_m = am_sub[am_sub["carrier"] == c_name]
            if not row_m.empty:
                by_y = row_m.iloc[0]["by_year"]
                fig_am.add_trace(
                    go.Bar(
                        x=by_y["year"].astype(str),
                        y=100.0 * by_y["q_l"],
                        name="Local passengers only",
                        legendgroup="l",
                        showlegend=(c_i == 0),
                        marker_color="#E76F51",
                        text=[f"{100*v:+.0f}%" for v in by_y["q_l"]],
                        textposition="outside",
                    ),
                    row=1,
                    col=c_i + 1,
                )
                fig_am.add_trace(
                    go.Bar(
                        x=by_y["year"].astype(str),
                        y=100.0 * by_y["q_a"],
                        name="Local + transfer passengers",
                        legendgroup="a",
                        showlegend=(c_i == 0),
                        marker_color="#2A9D8F",
                        text=[f"{100*v:+.0f}%" for v in by_y["q_a"]],
                        textposition="outside",
                    ),
                    row=1,
                    col=c_i + 1,
                )
            fig_am.update_xaxes(categoryorder="array", categoryarray=[str(y) for y in D2_SHARE_YEARS], row=1, col=c_i + 1)
        fig_am.update_layout(barmode="group", yaxis_title="Jan–Mar vs average month (%)", yaxis_range=[-48, 5], height=390, legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig_am, use_container_width=True)

        f_am_yr = am_sub[am_sub["carrier"] == "Korean full-service"].iloc[0]["by_year"]
        o_am_yr = am_sub[am_sub["carrier"] == "Foreign airlines"].iloc[0]["by_year"]
        l_am_yr = am_sub[am_sub["carrier"] == "Korean LCC"].iloc[0]["by_year"]
        xp_reading(
            f"""
            <ul>
              <li>Passengers per day in January–March compared with that year's average month. <b>Coral</b> = local passengers only; <b>teal</b> = local + transfer passengers. If transfer passengers fill the gap, the teal bar is much shorter than the coral one.</li>
              <li>Korean full-service airlines: in all {len(f_am_yr)} years transfer passengers make the January–March drop much smaller (on average {100*f_am_yr['q_l'].mean():+.0f}% → {100*f_am_yr['q_a'].mean():+.0f}%). Foreign airlines: smaller too ({100*o_am_yr['q_l'].mean():+.0f}% → {100*o_am_yr['q_a'].mean():+.0f}%). Korean LCCs (mostly Air Premia): no change ({100*l_am_yr['q_l'].mean():+.0f}% → {100*l_am_yr['q_a'].mean():+.0f}%), because almost none of their passengers transfer.</li>
              <li>Korean LCCs first flew to the Americas in October 2022 (Air Premia), so their panel starts in 2023.</li>
            </ul>
            """
        )

        st.markdown("##### Why only the Americas? The same comparison for every region (average of 2018, 2019, 2023, 2024, 2025)")
        comp = tot_df.sort_values("removed").copy()
        comp["label"] = comp["region"] + " · " + comp["carrier"]
        fig_buf = go.Figure(
            go.Bar(
                x=100.0 * np.maximum(comp["removed"], 0.0),
                y=comp["label"],
                orientation="h",
                marker_color=[D2_CARRIER_COLORS[c] for c in comp["carrier"]],
                text=[f"{100*max(v, 0):.0f}%" for v in comp["removed"]],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig_buf.update_layout(
            xaxis=dict(title="Share of the month-to-month swing removed by transfer passengers (%)", range=[0, 100 * comp["removed"].max() * 1.25]),
            yaxis=dict(categoryorder="array", categoryarray=comp["label"].tolist()),
            height=500,
        )
        st.plotly_chart(fig_buf, use_container_width=True)

        g_am_fsc = float(comp[(comp["region"] == "Americas") & (comp["carrier"] == "Korean full-service")]["removed"].iloc[0])
        g_am_for = float(comp[(comp["region"] == "Americas") & (comp["carrier"] == "Foreign airlines")]["removed"].iloc[0])
        rest_comp = comp[comp["region"] != "Americas"]
        max_rest_row = rest_comp.loc[rest_comp["removed"].idxmax()]
        xp_reading(
            f"""
            <ul>
              <li>For each region and airline type: how much smaller the month-to-month swing in passengers per day becomes when transfer passengers are added (5-year average). 40% = transfers remove 40% of the swing; 0% = no help.</li>
              <li>Only the Americas have a real buffer: transfer passengers remove {100*g_am_fsc:.0f}% of the swing for Korean full-service airlines and {100*g_am_for:.0f}% for foreign airlines. Everywhere else it is at most {100*max_rest_row['removed']:.0f}% ({max_rest_row['label']}), because far fewer passengers transfer there (tab 2).</li>
            </ul>
            """
        )

        xp_learned(
            '<div style="font-size: 1.15rem; font-weight: 800; margin-bottom: 6px;">Korean full-service airlines to the Americas can keep the same flights all year because of the transfer buffer.</div>'
            "In the quiet months they lose local passengers, but transfer passengers rise at the same time. In every year from 2018 to 2025, adding transfer passengers made the January–March drop much smaller (on average −16% → −7%). Outside the Americas this buffer is small. "
            "Korean LCCs flying long-haul (mostly Air Premia) have few transfer passengers and no such buffer."
        )

    # ---- D2 Tab 4 ----
    with d2_tabs[3]:
        d2_question("Could something else explain the results?")
        st.markdown("##### Check (tab 2): the supply response computed three ways (2025)")
        rm25 = d2["d2_rm25"]
        routes_all = d2["routes"]
        check_rows = []
        scatter_grps = [
            "Korean LCC (all regions)",
            "Korean full-service (all regions)",
            "Foreign airlines (all regions)",
            "Korean full-service, Americas",
        ]
        for g in scatter_grps:
            if g == "Korean full-service, Americas":
                sub = rm25[(rm25["carrier"] == "Korean full-service") & (rm25["region"] == "Americas")]
                agg = routes_all[(routes_all["year"] == 2025) & (routes_all["carrier"] == "Korean full-service") & (routes_all["region"] == "Americas")].groupby("month", as_index=False)[["passengers", "flights"]].sum()
            else:
                c_name = g.replace(" (all regions)", "")
                sub = rm25[rm25["carrier"] == c_name]
                agg = routes_all[(routes_all["year"] == 2025) & (routes_all["carrier"] == c_name)].groupby("month", as_index=False)[["passengers", "flights"]].sum()
            agg["pax_idx"] = agg["passengers"] / agg["passengers"].mean()
            agg["fl_idx"] = agg["flights"] / agg["flights"].mean()
            check_rows.append(
                {
                    "Group": g,
                    "Main result (route by route)": round(ols_slope_log(sub)[1], 2),
                    "Without Jan, Feb, Oct (holidays)": round(ols_slope_log(sub[~sub["month"].isin([1, 2, 10])])[1], 2),
                    "All routes added up": round(ols_slope_log(agg)[1], 2),
                }
            )
        chk_df = pd.DataFrame(check_rows)
        short_x = ["Main result (route by route)", "Without holiday months", "All routes added up"]
        fig_chk = go.Figure()
        for _, r_chk in chk_df.iterrows():
            g = r_chk["Group"]
            ys_c = [
                r_chk["Main result (route by route)"],
                r_chk["Without Jan, Feb, Oct (holidays)"],
                r_chk["All routes added up"],
            ]
            fig_chk.add_trace(
                go.Scatter(
                    x=short_x,
                    y=ys_c,
                    mode="lines+markers+text",
                    name=g,
                    line=dict(color=grp_colors[g], width=3, dash="dash" if "Americas" in g else "solid"),
                    marker=dict(size=10),
                    text=[f"{v:.2f}" for v in ys_c],
                    textposition="top center" if "LCC" in g or "Foreign" in g else "bottom center",
                )
            )
        fig_chk.update_layout(yaxis=dict(title="Supply response", range=[0, 1.15]), legend=dict(orientation="h", y=-0.2), height=380)
        st.plotly_chart(fig_chk, use_container_width=True)
        st.dataframe(chk_df, hide_index=True, use_container_width=True)

        xp_reading(
            f"""
            <ul>
              <li>One line per group; each dot is the supply response computed in a different way. Lines that keep their order = the result does not depend on the method.</li>
              <li><b>Without holidays:</b> Lunar New Year (Jan/Feb) and Chuseok 2025 (Oct) left out. <b>All routes added up:</b> months in which a route paused (0 flights) also count.</li>
              <li>Korean LCCs stay on top and full-service flights to the Americas at the bottom in all three ways. Adding up all routes even widens the gap (LCC {chk_df.loc[0, 'All routes added up']:.2f}, full-service to the Americas {chk_df.loc[3, 'All routes added up']:.2f}), because LCCs also pause whole routes in quiet months.</li>
            </ul>
            """
        )

        st.markdown("##### What we could not fix")
        st.markdown(
            f"""
- We count flights, not seats: airlines could adjust with smaller planes, which we cannot see.
- Flights are recorded only from January 2025, so the supply results in tab 2 rest on one year (2025).
- Korean LCCs to the Americas are mostly one airline (Air Premia, {100*d2['yp_share']:.0f}% of route-months), so 'LCCs have no buffer' rests on very few routes.
- We do not know where transfer passengers come from, so we cannot say why their demand peaks in the quiet months.
- The data has no nationality, so we only speak of local passengers (start or end their trip at Incheon), not of who they are.
- These are patterns, not proof of cause: transfer demand may also have its own seasons.
            """
        )

    # ---- D2 Tab 5 ----
    with d2_tabs[4]:
        d2_question("So what? What should airlines do with this?")
        st.markdown(
            "**Korean full-service airlines keep almost the same number of flights to the Americas all year, and their total passengers drop much less than local passengers in January–March, every year from 2018 to 2025: transfer passengers rise when local passengers fall. Long-haul LCCs have no such buffer.**"
        )
        tot_df = d2["d2_total_all"]
        am_fsc_row = tot_df[(tot_df["region"] == "Americas") & (tot_df["carrier"] == "Korean full-service")].iloc[0]
        resp_lcc = ols_slope_log(d2["d2_rm25"][d2["d2_rm25"]["carrier"] == "Korean LCC"])[1]
        resp_fsc_am = ols_slope_log(d2["d2_rm25"][(d2["d2_rm25"]["carrier"] == "Korean full-service") & (d2["d2_rm25"]["region"] == "Americas")])[1]

        b1, b2, b3 = st.columns(3)
        b1.metric(
            "Flights barely follow demand",
            f"+{10*resp_fsc_am:.0f}%",
            f"more flights per +10% pax, Korean FSC Americas (LCCs: +{10*resp_lcc:.0f}%)",
        )
        b2.metric(
            "Transfers shrink the swings",
            f"{100*am_fsc_row['sd_l']:.0f}% → {100*am_fsc_row['sd_a']:.0f}%",
            f"month-to-month swing without → with transfers ({int(am_fsc_row['years'])}-yr avg)",
        )
        b3.metric(
            "Quiet months run on transfers",
            f"{100*d2['off_mean']:.0f}% vs {100*d2['peak_mean']:.0f}%",
            "transfer share: Jan–Mar vs Sep–Oct (5-yr avg)",
        )

        st.markdown("##### How we got here")
        st.markdown(
            """
1. Tab 1: the Americas have a big season that comes back every year, so airlines know their quiet months.
2. Tab 2: Korean LCCs cut flights in the quiet months; Korean full-service airlines to the Americas keep almost the same schedule.
3. Tab 3: they can do this because of the transfer buffer: in every year from 2018 to 2025, when local passengers fall in January–March, transfer passengers make the drop much smaller.
4. Tab 4: the flight result holds when measured three ways.
            """
        )
        st.markdown("##### What airlines can do")
        st.markdown(
            """
- **Long-haul LCCs:** with no transfer passengers to fill the gap, cut flights in January–March or find transfer partners. A new long-haul route should not start in the quiet season.
- **Full-service airlines:** sell transfer fares to fill January–March, and keep seats for local passengers in the busy months (September–October).
            """
        )


# ==============================================================================
# TAB 4: AI
# ==============================================================================
with main_tabs[3]:
    st.subheader("Ethics Statement")
    st.info(
        "We understand the rules on data and AI use for this project, including following the license and privacy rules of every dataset we used, understanding all of our code, and knowing that presenting AI output as our own work may be academic misconduct. We certify that we have followed all of them. Any violation is our responsibility, and we agree to receive an F in this course if we have not.\n\n"
        "**Signed: 박선우, 송현정, 한우영, 신유진, Florian Urthaler**"
    )

    st.subheader("What AI Did and What We Did")
    ai_did_df = pd.DataFrame(
        {
            "Tab": ["PCA", "Data 1", "Data 2", "AI"],
            "R Shiny (AI vs Team)": [
                "We came up with the analysis ideas: why only boots work well, the 5-check, one-vs-rest and same-scale t-tests. We checked the AI output, found bugs and asked for simpler explanations. We also chose what stays in the app and explained why sandals, shoes and slippers are hard to tell apart.",
                "We discussed how to build on the topic from Project 2 and how to test the hypotheses we had set up. In Project 2 we looked at how much English had increased in Korean songs. This time we broadened the question to whether the emotions and scenes in the songs had also come to resemble pop songs. As we ran more analyses, the question itself shifted from 'Did K-pop get closer to pop?' to 'How did it get closer?', so we tied the emotion analysis and the scene analysis into one storyline. We then turned the key insights into a recommendation feature that finds K-pop songs from scene and emotion keywords or from a favorite pop song. We designed the UI to convey not only the results but also the analysis process behind them.",
                "We cleaned the airport data, chose the topic and changed direction when the first idea (exit rate of new LCC routes) failed because seasonal routes had been counted as stopped. We checked every AI result, removed unverified claims and asked for 5 years of data instead of 1–2 years. Finally, we built the story (seasons > flights > transfer buffer > checks), chose the Americas focus and decided what stays in the app.",
                "PCA: AI improved the UI and built the Upload tab. It turned the team's ideas into code, ran the tests for tabs 2–4 and suggested standardising the PCs. It also wrote the example that explains it.\n\n"
                "Data 1: AI helped us find external resources to support our analysis. It also showed us results from several approaches to the same question, which we used as a reference when setting the direction of our analysis. When we reviewed the analysis as a whole, AI pointed out logical gaps and errors, and we recalculated from the original data to correct them. For the UI, we either refined it directly in R Shiny or first built several layout options in HTML, compared them, and then moved the chosen one into R code. AI helped us in both cases.\n\n"
                "Data 2: AI turned the team's analysis ideas into code and built the charts for tabs 1–5. It ran the calculations (supply response, transfer buffer, 5-year checks) and suggested clearer measures, such as passengers per day and \"busiest ÷ quietest month\". It drafted the explanations and rewrote them when the team found claims that were not backed by the data.",
            ],
            "Streamlit (AI vs Team)": [
                "We gave AI our finished R Shiny code and the same data files, and explained which parts had to stay the same: the 64 × 64 grayscale images, the PC scores, the five-nearest-neighbour vote with its tie-break rule, and the saved accuracy results. When the Streamlit app was ready, we ran it ourselves and tested the same shoes as in the R Shiny app, including the tied-vote examples (IDs 26, 43, 575 and 2), to check that the Top 5 shoes, the predictions and the leave-one-out accuracies were the same. We also compared the eigenshoes, the category maps and the confusion matrix graph by graph. When something was different or an error appeared, we described the problem to AI and tested the fixed version again, until both apps gave the same results.",
                "We gave AI the lyrics data files and our R Shiny Data 1 tab, and listed what the Streamlit version had to include: every analysis step, graph and table, and the song recommendation features. We then ran both apps with the same settings and checked that the numbers, graphs and recommendations were the same. We also made sure that the explanation texts and conclusions were the ones we had written for the R Shiny app, and asked AI to fix any differences we found.",
                "We gave AI the cleaned route data and our R Shiny Data 2 tab, and explained the definitions it had to keep, such as local and transfer passengers, passengers per day and the years left out because of COVID. After the Streamlit app was built, we went through all five tabs and compared the key numbers with the R Shiny app: the size of the season in each region, the supply response of each airline type and the transfer buffer on the Americas routes. We checked that the graphs show the same patterns and that the questions, explanations and insights are the ones we wrote, and asked AI to correct anything that did not match.",
                "AI wrote the whole Python Streamlit app from our R Shiny code. It translated the PCA (NumPy), the shoe search, the accuracy calculations and the method comparison, rebuilt the Data 1 and Data 2 analyses with pandas, redrew all interactive graphs with Plotly, turned the R Shiny controls into Streamlit widgets, and saved the heavy results to files so that the app loads quickly. It also fixed the errors we reported until the results matched the R Shiny app.",
            ],
        }
    )
    st.dataframe(ai_did_df, hide_index=True, use_container_width=True)

    st.subheader("Reflections")
    refl_df = pd.DataFrame(
        {
            "Member": ["박선우", "송현정", "한우영", "신유진", "Florian Urthaler"],
            "Reflection": [
                "AI mainly served as a tool for directly implementing my ideas into code. It also helped guide the data analysis process by exploring different analytical approaches and presenting visualizations of the results. However, some of the visualizations and explanations provided by AI contained errors, and the biggest issue was that its reasoning sometimes involved significant logical leaps. Therefore, rather than directly incorporating AI-generated results, it was essential to double-check whether the results actually supported the interpretations and conclusions. Through this experience, I learned that AI-generated outputs should not be trusted without critical evaluation.",
                "In Data 2, AI helped me quickly explore the data, write the preprocessing code, compute statistics and build the graphs. But it often over-interpreted the results. It presented a small gap as a real effect, called local passengers \"Koreans\" although the data has no nationality, and counted seasonal routes as routes that had stopped. I found these problems by checking the numbers and graphs myself, and we tested them again with confidence intervals and several years of data.\n\n"
                "I also learned how much explanation matters. Because I worked on the analysis from the start, its flow felt obvious to me. But when I looked at analyses done by other team members, their flow sometimes felt awkward and their graphs were hard to read, and I realized my own analysis could look the same to others. So I added a question and a reason to each tab and turned the numbers into plain words. I learned that one definition can change a conclusion, that AI results must always be checked, and that a good analysis must be easy for others to follow.",
                "On the PCA tab, I tried to raise our accuracy, especially for sandals, the category our app recognised worst. I tested several ideas: changing the vote, giving each category's best PCs (found with t-tests) more weight (a \"5-check\"), using only those PCs, and standardising the PCs, an idea AI suggested. Only standardising clearly helped (74.9% → 77.0%, or 77.8% with the 5-check), and sandals stayed near 60%. The reason was that sandals are mostly mistaken for slippers: their open straps and holes live in small PCs that the distance hardly hears, and even at the best K about half of a sandal's detail is lost. So the limit was in the 64 × 64 grayscale images, not in the voting rule. AI was very useful for coding and testing these ideas quickly, but it sometimes misunderstood my requests or explained things too technically, so I had to check every result. I learned to keep asking why a result came out that way instead of just trying another method.\n\n"
                "Data 2 was harder. Our first idea was to use the one-year exit rate of new LCC routes to find which routes help LCCs survive. But we forgot to separate seasonal routes, which fly only in some months, from routes that really stopped, so our conclusions were wrong and we had to find a new direction. AI also made mistakes here. It sometimes wrote explanations it had not checked in our data, or drew conclusions from only one or two years, and I had to stop it and ask for proof each time. We re-analysed the data and found something we could defend: Korean full-service airlines keep almost the same flights to the Americas all year because transfer passengers rise when local passengers fall, and this holds in every year from 2018 to 2025. Getting there after the first idea failed was the most rewarding part of the project. The biggest lesson was that AI is fast but not reliable on its own: every number has to be checked against the data, and we should only show an analysis when we can say why it matters.",
                "I relied on AI a lot for the analysis in this project. It let me run calculations quickly and compare different ways of analyzing the same question, and it pointed out logical gaps when I tried to connect the results into one story. But the more results piled up, the harder it became to pull them together into a single insight. I had to accept that I couldn't use everything, and that an analysis that didn't fit the flow had to go, even when it felt like a waste. Visualization had its own problem. Results and graphs that felt connected to me, because I had done the analysis, looked full of logical jumps to someone seeing them for the first time. What helped most was explaining my analysis to a teammate who hadn't worked on it and listening to their feedback, and based on that I rebuilt almost every screen. I had packed several pieces of information into one graph to cut down the number of graphs, but was told it was hard to follow, so I split them up again. I first showed contributions as a percentage of the narrowed gap, but people said they had to do another calculation in their heads, so I switched everything to a single unit that makes sense at first glance. While polishing the explanations, I even found that I had misunderstood a measure I had created myself. Through all this, I realized how easily a graph can be read differently from what I intended and end up passing on distorted information. There were practical mistakes too: when linking Google Drive and Colab, I kept uploading files into a subfolder of the shared folder, so Colab couldn't find them, and I made this mistake several times.\n\n"
                "The biggest lesson from this project is that a visualization has to make sense to someone who knows nothing about the analysis, and that getting there takes countless rounds of revision and thought. Good analysis means linking one question to one graph and one conclusion so that a first-time reader can follow, rather than showing as many results as possible. The other big lesson was about how I use AI. I used to take AI output more or less at face value, but in this project I kept reviewing its answers until I actually understood them. Along the way I got better at checking what a result really measures before trusting it, making sure the numbers add up, and thinking ahead about how someone else will read a graph. If I simply follow the analysis AI suggests, it ends up driving the work, and I get plenty of results but no story. I need to set the questions and the direction myself, and use AI as a tool to calculate and check along the way.",
                "Compared to Project 2, I used AI to deepen our PCA analysis—exploring how individual PCs separate shoe categories, testing weighted distance methods, and building clearer visuals to explain how and why PCA works. AI also helped me port the R Shiny app to Streamlit and manage our Git repository. While it occasionally overcomplicated layouts or missed R-to-Python library differences, refining its output gave me a much clearer grasp of what separates strong, question-driven analysis from superficial results while keeping our team's scope focused.",
            ],
        }
    )
    st.dataframe(refl_df, hide_index=True, use_container_width=True)

    st.subheader("Contributions")
    contrib_df = pd.DataFrame(
        {
            "Member": ["박선우", "송현정", "한우영", "신유진", "Florian Urthaler"],
            "Contribution": [
                "I was primarily responsible for the emotion analysis section of the Data1 tab. I used external resources to extract emotion-related keywords and created the emotion dataset through a process of refinement and adjustment. I then analyzed this data to identify key insights related to emotions. I was also responsible for implementing the song recommendation feature, which recommends songs when users choose a Billboard song. Additionally, I participated in discussions about revisions to the PCA section.",
                "I restructured the PCA tab into an insight-driven flow (question > answer > graphs > what we learned) and analyzed why only boots were classified well, using score maps, difference images, t-statistics and a confusion matrix. I compared ways to improve classification by leave-one-out accuracy, added the photo upload tab and cached the results to speed up the app. In Data 2, I designed the research question and the flow of tabs 1–5, wrote the preprocessing script, and built the supply-response scatter plot (tab 2), checked the results three ways (tab 4) and wrote the key insight with actions for airlines (tab 5). Finally, I merged the code of each tab (PCA, Data 1 and Data 2) into one app and gave all tabs the same layout and design.",
                "Worked with 송현정 on the PCA tab: developed the analysis further, filled in parts where the explanations were missing, changed the UI and looked for insights. In Data 2, built the story and the presentation flow with 송현정 from the data we collected together, then found the visualisations that best explain each of our tabs and organised the content.",
                "I collected the Data 1 lyrics, extending the Melon year-end chart lyrics from 11 to 20 years through web crawling and newly collecting 20 years of Billboard lyrics. I was responsible for the scene analysis: I found the scenes in lyrics with an NMF topic model, designed an analysis that splits how much closer K-pop's emotions got to pop songs into four factors, checked the results in several ways, and drew the scene-side insights. I also designed how recommendation feature 1 picks songs, and designed and built its screen layout myself so it works like a real service. In the app, I built the scene analysis pages and added navigation such as a subtopic menu and appendix buttons. Throughout the project, I kept revising my analysis, explanations and graphs based on my teammates' feedback until they could be understood at a glance.",
                "Expanded the PCA tab (category-separability visuals and classification tests), ported the R Shiny app to Streamlit, managed the Git repository, and helped keep the team's analytical scope aligned.",
            ],
        }
    )
    st.dataframe(contrib_df, hide_index=True, use_container_width=True)
