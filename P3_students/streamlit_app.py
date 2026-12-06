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
# PAGE CONFIG & THEME
# ==============================================================================
st.set_page_config(
    page_title="Chipmunk",
    page_icon="🐿️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background-color: #F8F4EF; }
    .xp-answer {
        background: #F3EAE0; border-left: 6px solid #8B5E3C; border-radius: 10px;
        padding: 14px 18px; margin: 6px 0 16px; font-size: 1.08rem; font-weight: 650; color: #4A3222;
    }
    .xp-learned {
        background: #FAF1E4; border-left: 6px solid #C9A27E; border-radius: 10px;
        padding: 14px 18px; margin-top: 10px; font-size: 1.0rem; color: #4A3222;
    }
    .d2-question {
        font-size: 1.22rem; font-weight: 750; color: #1F2D3A; background: #FFFFFF;
        border: 2px solid #1F2D3A; border-radius: 12px; padding: 12px 18px; margin: 4px 0 16px;
    }
    .d2-why {
        background: #FBF8F4; border-left: 4px solid #7A5C45; border-radius: 8px;
        padding: 10px 14px; margin: 6px 0 12px; color: #4A3222;
    }
    .cat-badge {
        display: inline-block; padding: 2px 10px; border-radius: 999px;
        color: #FFFFFF; font-size: 0.85rem; font-weight: 600; margin-right: 4px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# CONSTANTS & PATHS (EXACT SAME LAYER AS app.R)
# ==============================================================================
IMAGE_SIDE = 64
PIXEL_COUNT = IMAGE_SIDE * IMAGE_SIDE
NEIGHBORS = 5
MAX_PCS = 100

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
CATALOGUE_DIR = DATA_DIR / "shoes"
CATALOGUE_CSV = DATA_DIR / "shoes_meta.csv"
CACHE_DIR = BASE_DIR / "generated" / "cache"
PY_PCA_CACHE = CACHE_DIR / "pca_cache_py.npz"
PY_LOO_CACHE = CACHE_DIR / "loo_cache_py.npz"
PY_METHODS_CACHE = CACHE_DIR / "methods_cache_py.npz"
ROUTES_FILE = DATA_DIR / "incheon_routes_monthly.csv"
D1_DIR = BASE_DIR / "pre_final_final"
D1_PY_DIR = D1_DIR / "cache" / "results_py"

CACHE_DIR.mkdir(parents=True, exist_ok=True)

# R Dark 3 style distinct palette for shoe categories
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
    # R stores matrix column-major; flatten(order="F") matches as.numeric(matrix) in R
    vec = np.round(np.clip(gray, 0.0, 1.0) * 255.0).flatten(order="F")
    return vec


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
    """Majority vote; ties broken by earliest appearance in nearest-neighbor rank order."""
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

    # LOO accuracy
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

    # Welch t-stats on PC1..PC10
    disc_pcs = min(10, k_max)
    pc_t_stats = np.zeros((disc_pcs, len(category_levels)), dtype=np.float64)
    for j, cn in enumerate(category_levels):
        is_cat = cats_arr == cn
        for p_idx in range(disc_pcs):
            t_res = stats.ttest_ind(
                scores[is_cat, p_idx], scores[~is_cat, p_idx], equal_var=False
            )
            pc_t_stats[p_idx, j] = abs(t_res.statistic)
    best_t_pcs = np.argsort(-pc_t_stats, axis=0)[:2, :]  # 0-indexed rows

    # Methods comparison at best K
    method_names = [
        "Current: 5 nearest shoes",
        "3 nearest shoes",
        "9 nearest shoes",
        "Closer shoes count more (9 shoes)",
        "Standardized PCs",
        "Standardized + 5-check",
        "One-vs-rest (2 PCs per category)",
    ]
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

        # Standardized + 5-check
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

        # One-vs-rest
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

    # Lost share matrix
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
        "methods_acc": methods_acc,
        "lost_share": lost_share,
        "lost_by_cat": lost_by_cat,
        "cat_diff": cat_diff,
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


def render_shoe_fig(vec: np.ndarray, title: str = "", signed: bool = False, bottom: str = "", bound: float | None = None):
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
        ax.set_title(title, fontsize=9.5, pad=6)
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
    return {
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


@st.cache_data(show_spinner="Loading Data 2 (Incheon Airport Routes)...")
def load_data2_bundle():
    routes = pd.read_csv(ROUTES_FILE, encoding="utf-8")
    routes["carrier"] = np.where(
        routes["airline_group"].isin(D2_CARRIERS[:2]),
        routes["airline_group"],
        "Foreign airlines",
    )

    # Tab 1: Demand by month in normal years
    sub1 = routes[
        routes["year"].isin(D2_NORMAL_YEARS)
        & routes["region"].isin(D2_REGIONS)
        & ~((routes["region"] == "Japan") & (routes["year"] == 2019))
    ].copy()
    d2_demand = (
        sub1.groupby(["region", "year", "month"], as_index=False)["passengers"].sum()
    )
    d2_demand["days"] = [
        days_in_month(y, m) for y, m in zip(d2_demand["year"], d2_demand["month"])
    ]
    d2_demand["p"] = d2_demand["passengers"] / d2_demand["days"]
    d2_demand["idx"] = d2_demand["p"] / d2_demand.groupby(["region", "year"])["p"].transform("mean")

    d2_demand_avg = (
        d2_demand.groupby(["region", "month"], as_index=False)
        .agg(idx=("idx", "mean"), lo=("idx", "min"), hi=("idx", "max"))
    )

    # Repeatability & season stats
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
        busy_m = [MONTH_ABB[m - 1] for m, v in zip(months_vals, idx_vals) if v >= 1.10]
        quiet_m = [MONTH_ABB[m - 1] for m, v in zip(months_vals, idx_vals) if v <= 0.90]
        season_rows.append(
            {
                "region": r,
                "ratio": float(idx_vals.max() / idx_vals.min()),
                "r": rep_r,
                "years": w.shape[1],
                "busy": ", ".join(busy_m) if busy_m else "none",
                "quiet": ", ".join(quiet_m) if quiet_m else "none",
                "peak": int(months_vals[np.argmax(idx_vals)]),
                "peak_pct": float(idx_vals.max() - 1.0),
                "low": int(months_vals[np.argmin(idx_vals)]),
                "low_pct": float(idx_vals.min() - 1.0),
            }
        )
    d2_season = pd.DataFrame(season_rows).sort_values("ratio", ascending=False)

    # Tab 2: Supply response (2025, routes active >= 12 of 18 months from Jan 2025)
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

    return {
        "routes": routes,
        "d2_demand_avg": d2_demand_avg,
        "d2_season": d2_season,
        "d2_rm25": d2_rm25,
        "d2_transfer_type": d2_transfer_type,
        "d2_total_all": d2_total_all,
    }


def ols_slope_log(df: pd.DataFrame) -> tuple[float, float]:
    x = np.log(df["pax_idx"].values)
    y = np.log(df["fl_idx"].values)
    b, a = np.polyfit(x, y, 1)
    return float(a), float(b)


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
        st.caption("Best K = highest leave-one-out accuracy (Explain PCA → tab 3).")

        st.divider()
        st.markdown("**Try a tied vote**")
        st.caption(
            "At K = 20, these shoes get a 2 : 2 : 1 vote. Click one to load it (K = 20) and inspect the tie-break."
        )
        t_cols = st.columns(4)
        for idx_btn, tid in enumerate([26, 43, 575, 2]):
            if t_cols[idx_btn].button(f"ID {tid}", key=f"tie_{tid}"):
                st.session_state["K_slider"] = 20
                st.session_state["cat_id"] = tid
                st.rerun()
        st.caption(
            "ID 575 and ID 2: the nearest shoe's category loses because it has only 1 vote."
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
            m3.metric("Result", "Correct ✅" if correct else "Incorrect ❌")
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
                st.dataframe(search_res["top5"], hide_index=True, use_container_width=True)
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
                        f"{search_res['prediction']} wins because its closest shoe is at rank #{rank_pos}."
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

            with st.expander("How are the distance and the predicted category decided?"):
                st.markdown(
                    """
                    1. **Distance:** Every shoe is turned into $K$ PC scores. The distance between the selected shoe ($q$) and a catalogue shoe ($s$) is the straight-line (Euclidean) distance between their first $K$ scores:
                       $$d(q, s) = \\sqrt{\\sum_{k=1}^{K} (q_k - s_k)^2}$$
                    2. **Majority vote:** The 5 nearest shoes each vote for their own category.
                    3. **Tie-break:** If two categories tie in votes, the one whose shoe appears earliest in rank order (closest distance) wins.
                    """
                )
                if Path("www/distance.jpg").exists():
                    st.image("www/distance.jpg")

            st.divider()
            st.subheader("PCA Image Comparison")
            ic1, ic2, ic3 = st.columns(3)
            with ic1:
                st.pyplot(render_shoe_fig(q_vec, "Selected Shoe"))
                st.caption("Chosen catalogue photo (64 × 64 grayscale = 4,096 pixels).")
            with ic2:
                st.pyplot(render_shoe_fig(pca["x_bar"], "Average Shoe"))
                st.caption("Pixel-by-pixel average of all catalogue photos.")
            with ic3:
                rec_vec = reconstruct_shoe(pca, q_vec, K_val)
                st.pyplot(render_shoe_fig(rec_vec, f"PCA Reconstruction (K = {K_val})"))
                cum_var = float(np.cumsum(pca["var_explained"])[K_val - 1])
                lost_pct = 100.0 * float(pca["lost_share"][q_row, K_val - 1])
                st.caption(
                    f"K = {K_val} keeps {cum_var:.1f}% of pixel variance; this shoe loses {lost_pct:.0f}% of its detail."
                )

    # --- PCA Subtab 2: Explain PCA ---
    with pca_subtabs[1]:
        best_k = pca["loo_best_k"]
        best_acc_vec = pca["loo_by_cat"][best_k - 1]
        easiest = cat_levels[int(np.argmax(best_acc_vec))]
        hardest = cat_levels[int(np.argmin(best_acc_vec))]
        hard_curve = pca["loo_by_cat"][:, cat_levels.index(hardest)]

        st.subheader("Key findings")
        st.markdown(
            f"""
            1. PCA's two biggest patterns are **overall brightness** (PC1, {pca['var_explained'][0]:.0f}% of pixel variation) and **shaft height** (PC2, {pca['var_explained'][1]:.0f}%), not small details such as straps.
            2. So **{easiest.lower()}** are easy to recognise ({100*best_acc_vec.max():.0f}% correct) but **{hardest.lower()}** are not ({100*best_acc_vec.min():.0f}%); overall accuracy is **{100*pca['loo_overall'][best_k-1]:.0f}%** at the best K = {best_k}.
            3. Adding PCs does not fix this: {hardest.lower()} accuracy peaks at {100*hard_curve.max():.0f}% (K = {int(np.argmax(hard_curve))+1}) and ends at {100*hard_curve[-1]:.0f}% (K = {pca['k_max']}).
            4. Better ways of using the PC scores help only a little: the best idea reaches {100*pca['methods_acc'][:, 0].max():.0f}% (from {100*pca['methods_acc'][0, 0]:.0f}%), so the limit is in the 64 × 64 grayscale images.
            """
        )

        xp_tabs = st.tabs(
            [
                "1. What does PCA look at?",
                "2. Which shoes can it tell apart?",
                "3. How many PCs, and what is the limit?",
                "4. Can we do better?",
            ]
        )

        with xp_tabs[0]:
            st.markdown(
                f'<div class="xp-answer">The biggest patterns are overall brightness (PC1, {pca["var_explained"][0]:.0f}%) and shaft height (PC2, {pca["var_explained"][1]:.0f}%), not details like straps or open toes.</div>',
                unsafe_allow_html=True,
            )
            c_avg, c_txt = st.columns([4, 8])
            with c_avg:
                st.pyplot(render_shoe_fig(pca["x_bar"], "Average shoe"))
            with c_txt:
                st.markdown(
                    """
                    - **Sharp sole and toe:** almost every catalogue shoe has them in the same place.
                    - **Blurry area above the ankle:** this is where shoes differ most, because some shoes have a tall shaft and most do not.
                    """
                )
            st.subheader("The four biggest patterns (eigenshoes)")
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
            st.markdown(
                '<div class="xp-learned"><b>What we learned:</b> PCA does not know the categories. It ranks patterns by variance across photos, so its biggest patterns are brightness and shaft height.</div>',
                unsafe_allow_html=True,
            )

        with xp_tabs[1]:
            easiest_idx = cat_levels.index(easiest)
            st.markdown(
                f'<div class="xp-answer">Only {easiest.lower()} stand apart ({100*pca["loo_by_cat"][K_val-1, easiest_idx]:.0f}% correct at K = {K_val}), because they are the only category marked by one big pattern: a tall shaft (PC2).</div>',
                unsafe_allow_html=True,
            )
            # Score map panels
            q_row = int(np.where(meta_df["id"].values == int(cat_id))[0][0])
            s_res = find_similar_shoes(pca, pca["X"][q_row], K_val, exclude_id=int(cat_id))
            top5_rows = [int(np.where(meta_df["id"].values == i)[0][0]) for i in s_res["top5"]["ID"]]
            xy = pca["scores"][:, :2]

            nrows_sub = int(np.ceil(len(cat_levels) / 2))
            fig_map = make_subplots(
                rows=nrows_sub,
                cols=2,
                shared_xaxes=True,
                shared_yaxes=True,
                subplot_titles=[
                    f"{cn}: {100*pca['loo_by_cat'][K_val-1, i]:.0f}% correct at K = {K_val}"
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
                        marker=dict(color="#E74C3C", size=10, symbol="circle-open", line=dict(width=2)),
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
                        marker=dict(color="black", size=11, symbol="diamond", line=dict(color="#FFD43B", width=2)),
                    ),
                    row=r_p,
                    col=c_p,
                )
            fig_map.update_layout(height=650, legend=dict(orientation="h", y=-0.12))
            st.plotly_chart(fig_map, use_container_width=True)

            # Category difference images
            st.subheader("How each category differs from the average shoe")
            bound = max(float(np.max(np.abs(d))) for d in pca["cat_diff"].values())
            d_cols = st.columns(len(cat_levels))
            for idx_c, cn in enumerate(cat_levels):
                diff_vec = pca["cat_diff"][cn]
                rmse_diff = float(np.sqrt(np.mean(diff_vec**2)))
                with d_cols[idx_c]:
                    st.pyplot(
                        render_shoe_fig(
                            diff_vec,
                            f"{cn} - average",
                            signed=True,
                            bound=bound,
                            bottom=f"difference size {rmse_diff:.1f}",
                        )
                    )

            # |t|-statistics across PC1..PC10
            st.subheader("Which PCs separate each category? (Welch |t| on PC1–PC10)")
            pc_labels = [f"PC{p+1}" for p in range(pca["pc_t_stats"].shape[0])]
            y_max_t = 1.15 * float(np.max(pca["pc_t_stats"]))
            fig_t = make_subplots(rows=nrows_sub, cols=2, shared_xaxes=True, subplot_titles=cat_levels)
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
                    ),
                    row=r_p,
                    col=c_p,
                )
                fig_t.update_yaxes(range=[0, y_max_t], row=r_p, col=c_p)
            fig_t.update_layout(height=450)
            st.plotly_chart(fig_t, use_container_width=True)

            # Confusion matrix at current K
            st.subheader(f"Confusion Matrix (Leave-One-Out at K = {K_val})")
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
                    text=[[f"{cm_vals[r, c]}<br>({cm_pct[r, c]:.0f}%)" for c in range(len(cat_levels))] for r in range(len(cat_levels))],
                    texttemplate="%{text}",
                )
            )
            fig_cm.update_layout(
                xaxis=dict(title="Predicted category", side="top"),
                yaxis=dict(title="Real category", autorange="reversed"),
                height=380,
            )
            st.plotly_chart(fig_cm, use_container_width=True)

        with xp_tabs[2]:
            st.markdown(
                f'<div class="xp-answer">No. Overall accuracy levels off at about {100*pca["loo_overall"][best_k-1]:.0f}% (best K = {best_k}), and {hardest.lower()} even get worse with more PCs: {100*hard_curve.max():.0f}% at K = {int(np.argmax(hard_curve))+1}, {100*hard_curve[-1]:.0f}% at K = {pca["k_max"]}.</div>',
                unsafe_allow_html=True,
            )
            fig_acc = go.Figure()
            ks_x = np.arange(1, pca["k_max"] + 1)
            fig_acc.add_trace(
                go.Scatter(
                    x=ks_x,
                    y=100.0 * pca["loo_overall"],
                    mode="lines",
                    name="Overall",
                    line=dict(color="black", width=4),
                )
            )
            for j, cn in enumerate(cat_levels):
                fig_acc.add_trace(
                    go.Scatter(
                        x=ks_x,
                        y=100.0 * pca["loo_by_cat"][:, j],
                        mode="lines",
                        name=cn,
                        line=dict(color=cat_colors[cn], width=2, dash="dash"),
                    )
                )
            fig_acc.add_vline(x=K_val, line_dash="dot", line_color="#E76F51", annotation_text=f"Selected K={K_val}")
            fig_acc.add_vline(x=best_k, line_dash="dash", line_color="gray", annotation_text=f"Best K={best_k}")
            fig_acc.update_layout(
                xaxis_title="Number of PCs (K)",
                yaxis_title="Leave-one-out accuracy (%)",
                yaxis_range=[0, 100],
                height=420,
            )
            st.plotly_chart(fig_acc, use_container_width=True)

            st.subheader("What PCA throws away: detail lost by category")
            lost_vals = [100.0 * float(pca["lost_by_cat"][cn][K_val - 1]) for cn in cat_levels]
            fig_lost = px.bar(
                x=cat_levels,
                y=lost_vals,
                color=cat_levels,
                color_discrete_map=cat_colors,
                labels={"x": "", "y": "Detail lost (%)"},
                title=f"Average detail lost at K = {K_val}",
            )
            fig_lost.update_layout(showlegend=False, yaxis_range=[0, 100], height=340)
            st.plotly_chart(fig_lost, use_container_width=True)

        with xp_tabs[3]:
            acc_mat = pca["methods_acc"]
            m_names = pca["method_names"]
            best_m_idx = int(np.argmax(acc_mat[:, 0]))
            std_idx = m_names.index("Standardized PCs")
            std_gain = 100.0 * (acc_mat[std_idx, 0] - acc_mat[0, 0])
            st.markdown(
                f'<div class="xp-answer">A little. Giving every PC the same weight raises accuracy by {std_gain:.1f} points, and the best idea ({m_names[best_m_idx]}) reaches {100*acc_mat[best_m_idx, 0]:.1f}%, up from {100*acc_mat[0, 0]:.1f}%.</div>',
                unsafe_allow_html=True,
            )
            view_col = st.radio(
                "View accuracy for:",
                ["Overall"] + cat_levels,
                horizontal=True,
            )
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
                )
            )
            fig_m.add_vline(x=now_v, line_dash="dash", line_color="#264653")
            fig_m.update_layout(
                xaxis=dict(title=f"{view_col} accuracy (%)", range=[0, 105]),
                height=420,
            )
            st.plotly_chart(fig_m, use_container_width=True)

            tbl_df = pd.DataFrame(
                {
                    "Method": m_names,
                    "Overall": [f"{100*v:.1f}%" for v in acc_mat[:, 0]],
                    **{
                        cn: [f"{100*v:.1f}%" for v in acc_mat[:, j + 1]]
                        for j, cn in enumerate(cat_levels)
                    },
                }
            )
            st.dataframe(tbl_df, hide_index=True, use_container_width=True)

    # --- PCA Subtab 3: Upload ---
    with pca_subtabs[2]:
        st.subheader("Upload your own shoe photo")
        u1, u2 = st.columns([5, 7])
        with u1:
            up_file = st.file_uploader("Choose a PNG or JPG image", type=["png", "jpg", "jpeg"])
            up_flip = st.checkbox("Flip left-right (if your shoe faces the other way)", value=False)
            st.caption(
                "For best results: one shoe seen from the side on a white/light background filling most of the frame."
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
                st.dataframe(up_res["top5"], hide_index=True, use_container_width=True)

            p1, p2 = st.columns(2)
            with p1:
                st.pyplot(render_shoe_fig(up_vec, "What the app sees (64 × 64 grayscale)"))
            with p2:
                st.pyplot(render_shoe_fig(reconstruct_shoe(pca, up_vec, K_val), f"Rebuilt from K = {K_val} PCs"))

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

# ==============================================================================
# TAB 2: DATA 1 (K-POP & BILLBOARD EMOTION & SCENE ANALYSIS)
# ==============================================================================
with main_tabs[1]:
    st.header("How pop-like have Korean songs become?")
    st.caption(
        "We counted the lyrics of the Melon year-end charts and the Billboard Year-End Hot 100 from 2006–2025 in 18 emotions and compared them."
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
        d1_subtabs = st.tabs(["1. Direction & Topic", "2. Insights", "3. Analysis Process", "Recommendations"])

        with d1_subtabs[0]:
            st.subheader("1. Are K-pop and Billboard songs growing closer emotionally?")
            c1, c2 = st.columns(2)
            with c1:
                eng_ym = m1["conf"]["valid"]["eng"]["ym"]
                engemo_yr = m1["engemo"]["yr"]
                st.metric("English share of lyrics (2006 → 2025)", f"{eng_ym[0]:.0f}% → {eng_ym[-1]:.0f}%")
                st.metric("English share of emotion words", f"{100*engemo_yr[0]:.0f}% → {100*engemo_yr[-1]:.0f}%")
                st.info(
                    "Stage 1 conclusion: Both English lyrics and English emotion words grew in Korean songs. Did the emotions songs express also come to resemble pop songs?"
                )
            with c2:
                fig_eng = go.Figure()
                fig_eng.add_trace(
                    go.Scatter(x=m1["years"], y=eng_ym, mode="lines+markers", name="English share of all lyrics", line=dict(color="#e3120b"))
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
                fig_eng.update_layout(title="English in K-pop lyrics (yearly average %)", height=320)
                st.plotly_chart(fig_eng, use_container_width=True)

            st.subheader("Data & Emotion Dictionary (18 Emotions)")
            st.dataframe(d1["dict"], hide_index=True, use_container_width=True)

        with d1_subtabs[1]:
            st.markdown(
                """
                <div class="xp-answer">
                Over the past 20 years, K-pop's emotions have moved closer to pop songs.<br>
                • Emotion (①–③): It is not that Korean lyrics came to resemble pop songs—the share of English lyrics, whose emotion mix differs from Korean lyrics, grew.<br>
                • Scene (④–⑤): Breakup (이별) songs shrank, and within the same scene English grew (e.g., Self-Assertion / 당당함 singing Gleeful & Confident in English).
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.dataframe(d1["cfemo"], hide_index=True, use_container_width=True)

        with d1_subtabs[2]:
            st.subheader("① Convergence & Who Moved Closer")
            p_a, p_b = st.columns(2)
            with p_a:
                fig_conv = px.line(
                    d1["conv_tab"],
                    x="year",
                    y="full",
                    markers=True,
                    title="Distance between K-pop average and Billboard average",
                    labels={"full": "Distance (1 - cosine similarity)"},
                )
                fig_conv.update_traces(line_color="#e3120b")
                st.plotly_chart(fig_conv, use_container_width=True)
            with p_b:
                mv = d1["moved_tab"]
                fig_mov = go.Figure()
                fig_mov.add_trace(go.Scatter(x=mv["year"], y=mv["K"], mode="lines+markers", name="K-pop → Billboard 20-yr avg", line=dict(color="#e3120b")))
                fig_mov.add_trace(go.Scatter(x=mv["year"], y=mv["B"], mode="lines+markers", name="Billboard → K-pop 20-yr avg", line=dict(color="#2e6f8e")))
                fig_mov.update_layout(title="Who moved closer? (K-pop moved; Billboard stayed put)")
                st.plotly_chart(fig_mov, use_container_width=True)

            st.subheader("② Counterfactual: What if the English share had not grown?")
            cf_df = d1["cf"]
            fig_cf = go.Figure()
            fig_cf.add_trace(go.Bar(x=cf_df["period"], y=cf_df["actual"], name="Actual distance", marker_color="#e3120b"))
            fig_cf.add_trace(go.Bar(x=cf_df["period"], y=cf_df["frozen"], name=f"English fixed at {100*m1['cf_s0']:.0f}%", marker_color="#A8B5BF"))
            fig_cf.update_layout(barmode="group", yaxis_title="Distance to Billboard", height=360)
            st.plotly_chart(fig_cf, use_container_width=True)

            st.subheader("③ Emotion Profile by Language Part")
            prof = d1["engemo_prof"]
            fig_prof = go.Figure()
            for r_lbl, disp_lbl, col_hex in [
                ("bb", "Billboard", "#2e6f8e"),
                ("en", "K-pop English part", "#e3120b"),
                ("ko", "K-pop Korean part", "#f0b4b0"),
            ]:
                if r_lbl in prof.index:
                    fig_prof.add_trace(
                        go.Bar(x=EMO, y=100.0 * prof.loc[r_lbl, EMO].values, name=disp_lbl, marker_color=col_hex)
                    )
            fig_prof.update_layout(barmode="group", yaxis_title="Share (%)", height=400)
            st.plotly_chart(fig_prof, use_container_width=True)

        with d1_subtabs[3]:
            st.subheader("Find K-pop Songs by Pop Song Emotion Similarity (Feature 2)")
            SB = d1["songs_B"]
            SM = d1["songs_M"]
            QB = SB[EMO].values
            CM = SM[EMO].values
            enM = d1["enM"]
            koM = d1["koM"]

            song_labels = [f"{t} – {a} ({y})" for t, a, y in zip(SB["title"], SB["artist"], SB["year"])]
            sel_idx = st.selectbox("Choose a Billboard song:", range(len(song_labels)), format_func=lambda i: song_labels[i])

            p = QB[sel_idx]
            top_emo_idx = int(np.argmax(p))
            sim = (CM @ p) / (np.linalg.norm(CM, axis=1) * np.linalg.norm(p))
            cand = np.where(np.argmax(CM, axis=1) == top_emo_idx)[0]
            picks = cand[np.argsort(-sim[cand])[:5]].tolist()
            if len(picks) < 5:
                others = [i for i in np.argsort(-sim) if i not in cand]
                picks.extend(others[: 5 - len(picks)])

            st.info(
                f"Selected: **{song_labels[sel_idx]}** · Top emotion: **{EMO[top_emo_idx]}** ({100*p[top_emo_idx]:.0f}%) · Matching K-pop candidates: **{len(cand)}**"
            )

            rec_rows = []
            for rank_i, j in enumerate(picks, start=1):
                w_en = float(enM[j] @ p)
                w_ko = float(koM[j] @ p)
                en_contrib = 100.0 * w_en / (w_en + w_ko) if (w_en + w_ko) > 0 else 0.0
                rec_rows.append(
                    {
                        "Rank": rank_i,
                        "Title": SM["title"].iloc[j],
                        "Artist": SM["artist"].iloc[j],
                        "Year": int(SM["year"].iloc[j]),
                        "Top Emotion": EMO[int(np.argmax(CM[j]))],
                        "Cosine Similarity": f"{100*sim[j]:.1f}%",
                        "Similarity from English Lyrics": f"{en_contrib:.0f}%",
                    }
                )
            st.dataframe(pd.DataFrame(rec_rows), hide_index=True, use_container_width=True)

            if d1["sc_songs"] is not None:
                st.divider()
                st.subheader("Find K-pop Songs by Scene & Emotion (Feature 1)")
                sc_df = d1["sc_songs"]
                scenes = sorted(sc_df["scene"].dropna().unique().tolist())
                sc_c1, sc_c2, sc_c3 = st.columns(3)
                chosen_scene = sc_c1.selectbox("① Scene in the song", scenes)
                chosen_emo = sc_c2.selectbox("② Emotion you want to feel", EMO, index=EMO.index("Sad") if "Sad" in EMO else 0)
                eng_rng = sc_c3.slider("③ English share (%)", 0, 100, (0, 100), step=5)
                pool = sc_df[
                    (sc_df["scene"] == chosen_scene)
                    & (sc_df["eng_pct"] >= eng_rng[0])
                    & (sc_df["eng_pct"] <= eng_rng[1])
                ].sort_values(chosen_emo, ascending=False).head(5)
                if pool.empty:
                    st.warning("No candidate songs in this English-share range.")
                else:
                    st.dataframe(
                        pool[["title", "artist", "year", "scene", chosen_emo, "eng_pct"]],
                        hide_index=True,
                        use_container_width=True,
                    )

# ==============================================================================
# TAB 3: DATA 2 (INCHEON AIRPORT ROUTES)
# ==============================================================================
with main_tabs[2]:
    st.header("Passengers drop in the quiet months. Do airlines cut flights, and if not, who fills the seats?")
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

    with d2_tabs[0]:
        st.markdown('<div class="d2-question">Q. Which months are busy and which are quiet, and do they come back every year?</div>', unsafe_allow_html=True)
        avg_df = d2["d2_demand_avg"]
        z_mat = np.zeros((len(D2_REGIONS), 12))
        for r_i, reg in enumerate(D2_REGIONS):
            sub = avg_df[avg_df["region"] == reg].sort_values("month")
            z_mat[r_i, :] = 100.0 * (sub["idx"].values - 1.0)
        lim = float(np.max(np.abs(z_mat)))
        fig_heat = go.Figure(
            data=go.Heatmap(
                z=z_mat,
                x=MONTH_ABB,
                y=D2_REGIONS,
                zmin=-lim,
                zmax=lim,
                colorscale=[[0, "#457B9D"], [0.5, "#FFFFFF"], [1, "#E76F51"]],
                text=[[f"{v:+.0f}%" for v in row] for row in z_mat],
                texttemplate="%{text}",
            )
        )
        fig_heat.update_layout(yaxis=dict(autorange="reversed"), height=340)
        st.plotly_chart(fig_heat, use_container_width=True)

        s_df = d2["d2_season"]
        st.dataframe(
            pd.DataFrame(
                {
                    "Region": s_df["region"],
                    "Busy months (+10% or more)": s_df["busy"],
                    "Quiet months (−10% or less)": s_df["quiet"],
                    "Busiest ÷ quietest": [f"{v:.2f}×" for v in s_df["ratio"]],
                    "Year-to-year correlation (r)": [f"{v:.2f}" for v in s_df["r"]],
                }
            ),
            hide_index=True,
            use_container_width=True,
        )

    with d2_tabs[1]:
        st.markdown('<div class="d2-question">Q. When passengers go up and down, do airlines add and cut flights?</div>', unsafe_allow_html=True)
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
            title="Share of passengers who change planes at Incheon (2025)",
        )
        fig_type.update_layout(height=340)
        st.plotly_chart(fig_type, use_container_width=True)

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
                )
            )
            fig_sc.add_trace(
                go.Scatter(
                    x=xs,
                    y=np.exp(a) * (xs**b),
                    mode="lines",
                    name=f"{g} slope: {b:.2f}",
                    line=dict(color=grp_colors[g], width=3.5),
                )
            )
        fig_sc.update_xaxes(type="log", title="Passengers (1 = route's average month)")
        fig_sc.update_yaxes(type="log", title="Flights (1 = route's average month)")
        fig_sc.update_layout(height=460)
        st.plotly_chart(fig_sc, use_container_width=True)

    with d2_tabs[2]:
        st.markdown(
            '<div class="d2-question">Q. Americas routes: same flights, fewer local passengers in Jan–Mar. Who fills the seats?</div>',
            unsafe_allow_html=True,
        )
        tot_df = d2["d2_total_all"]
        am_sub = tot_df[tot_df["region"] == "Americas"]
        fig_am = make_subplots(rows=1, cols=3, shared_yaxes=True, subplot_titles=D2_CARRIERS)
        for c_i, c_name in enumerate(D2_CARRIERS):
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
                    ),
                    row=1,
                    col=c_i + 1,
                )
        fig_am.update_layout(barmode="group", yaxis_title="Jan–Mar vs average month (%)", height=380)
        st.plotly_chart(fig_am, use_container_width=True)

        comp = tot_df.sort_values("removed")
        comp["label"] = comp["region"] + " · " + comp["carrier"]
        fig_buf = px.bar(
            comp,
            x=100.0 * np.maximum(comp["removed"], 0.0),
            y="label",
            color="carrier",
            orientation="h",
            color_discrete_map=D2_CARRIER_COLORS,
            labels={"x": "Share of month-to-month swing removed by transfers (%)", "y": ""},
            title="Transfer buffer across all regions (2018–2025 average)",
        )
        fig_buf.update_layout(height=480)
        st.plotly_chart(fig_buf, use_container_width=True)

    with d2_tabs[3]:
        st.markdown('<div class="d2-question">Q. Could something else explain the results?</div>', unsafe_allow_html=True)
        rm25 = d2["d2_rm25"]
        routes_all = d2["routes"]
        check_rows = []
        for g in [
            "Korean LCC (all regions)",
            "Korean full-service (all regions)",
            "Foreign airlines (all regions)",
            "Korean full-service, Americas",
        ]:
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
        st.dataframe(pd.DataFrame(check_rows), hide_index=True, use_container_width=True)

    with d2_tabs[4]:
        st.markdown('<div class="d2-question">Q. So what? What should airlines do with this?</div>', unsafe_allow_html=True)
        st.markdown(
            """
            <div class="xp-learned">
            <b>Key Insight:</b> Korean full-service airlines keep almost the same number of flights to the Americas all year, and their total passengers drop much less than local passengers in January–March every year from 2018 to 2025 because transfer passengers rise when local passengers fall. Long-haul LCCs have no such buffer.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            - **Long-haul LCCs:** With no transfer passengers to fill the gap, cut flights in January–March or establish interline/transfer partnerships. Avoid launching new long-haul routes during the Q1 quiet season.
            - **Full-service airlines:** Actively price and market connecting transfer itineraries through Incheon in January–March, while protecting seat inventory for higher-yield local passengers during September–October peak months.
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
                "Team conceived the analysis ideas (why only boots classify well, 5-check, one-vs-rest, same-scale t-tests), verified AI outputs, fixed bugs, and wrote explanations. AI improved UI, built Upload tab, and suggested standardizing PCs.",
                "Team designed hypotheses tying emotion & scene analyses into one storyline and built recommendation features. AI assisted with external resource search, alternative statistical checks, and UI code translation.",
                "Team cleaned airport data, pivoted away from seasonal-route exit-rate errors, enforced 5-year checks, and structured the Americas transfer-buffer narrative. AI coded Plotly charts and drafted explanations.",
                "AI translated team ideas into R Shiny code across PCA, Data 1, and Data 2 while the team audited every number against raw data.",
            ],
            "Streamlit (AI vs Team)": [
                "Team provided finished R Shiny code and verified that 64×64 grayscale vectors, PC scores, 5-NN tie-breaks (IDs 26, 43, 575, 2), and LOO accuracies matched R Shiny.",
                "Team exported pre_final_final results and verified emotion convergence plots, counterfactual bars, and top-5 song recommendations against R Shiny.",
                "Team verified regional seasonality ratios, log-log supply response slopes, and Americas transfer-buffer figures across all 5 tabs.",
                "AI ported the full R Shiny app into Python Streamlit using NumPy, SciPy, pandas, and Plotly with disk caching for fast cloud deployment.",
            ],
        }
    )
    st.dataframe(ai_did_df, hide_index=True, use_container_width=True)

    st.subheader("Reflections")
    refl_df = pd.DataFrame(
        {
            "Member": ["박선우", "송현정", "한우영", "신유진", "Florian Urthaler"],
            "Reflection": [
                "AI helped implement ideas into code and explore visualizations, but occasionally made logical leaps. Every AI explanation had to be double-checked against the underlying data.",
                "AI accelerated preprocessing and plotting in Data 2, but initially over-interpreted small gaps and mislabeled local passengers. Structuring each tab around a clear question and reason made the flow readable for first-time viewers.",
                "Testing classification improvements on PCA showed that standardizing PCs helped slightly (74.9% → 77.0%), while sandals stayed near 60% due to 64×64 grayscale resolution limits. In Data 2, separating seasonal routes from exited routes was critical.",
                "AI helped test multiple angles quickly and spot logical gaps, though keeping the narrative focused required cutting extra charts and unifying units so readers would not have to calculate mentally.",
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
                "Led Data 1 emotion analysis, built the emotion dictionary dataset, implemented Feature 2 pop-song recommendation, and contributed to PCA discussions.",
                "Restructured PCA tab into question-answer-graph-takeaway flow, built LOO accuracy & upload tab, wrote Data 2 preprocessing and tabs 1–5, and unified UI styling across all tabs.",
                "Collaborated on PCA separability analysis and UI explanations, and co-developed the Data 2 story flow and visualizations.",
                "Collected 20 years of Melon and Billboard lyrics, ran NMF scene topic modeling, built the 4-part gap decomposition, and designed Feature 1 recommendations.",
                "Expanded the PCA tab (category-separability visuals and classification tests), ported the R Shiny app to Streamlit, managed the Git repository, and helped keep the team's analytical scope aligned.",
            ],
        }
    )
    st.dataframe(contrib_df, hide_index=True, use_container_width=True)
