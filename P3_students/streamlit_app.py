"""
Chipmunk - Python Streamlit port of the R Shiny app (Project 3).

Same four tabs (PCA, Data 1, Data 2, AI), same questions, same texts and the
same numbers as the R app. Run it from the project folder (the one that holds
data/ and pre_final_final/):

    streamlit run app.py

The first start computes the PCA, the leave-one-out accuracy and the method
comparison once and saves them in generated/cache/, like the R app does.
"""

import html as _html
import itertools
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from plotly.subplots import make_subplots
from scipy import stats

st.set_page_config(page_title="Chipmunk", page_icon="🐿️", layout="wide",
                   initial_sidebar_state="expanded")

# ==============================================================================
# CONSTANTS & PATHS (same names as the R app)
# ==============================================================================
IMAGE_SIDE = 64
NEIGHBORS = 5
MAX_PCS = 100
DISC_PCS = 10                                   # PCs used for the Welch t-tests

# All paths are relative to the folder that holds app.py (the R project folder),
# so the app finds its data no matter where streamlit is started from.
BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
CATALOGUE_DIR = DATA_DIR / "shoes"
CATALOGUE_CSV = DATA_DIR / "shoes_meta.csv"
CACHE_DIR = BASE / "generated" / "cache"
PCA_FILE = CACHE_DIR / "pca_cache.npz"
LOO_FILE = CACHE_DIR / "loo_accuracy.npz"
METHODS_FILE = CACHE_DIR / "methods_cache.npz"
ROUTES_FILE = DATA_DIR / "incheon_routes_monthly.csv"
D1_DIR = BASE / "pre_final_final"
D1_CACHE = D1_DIR / "cache" / "results_py"
D1_CACHE_CANDIDATES = [
    D1_CACHE,                                             # <app folder>/pre_final_final/cache/results_py
    BASE / "cache" / "results_py",                        # <app folder>/cache/results_py
    Path.cwd() / "pre_final_final" / "cache" / "results_py",  # folder streamlit was started from
]
DISTANCE_IMG = BASE / "www" / "distance.jpg"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# The R app colours categories with hcl.colors(n, palette = "Dark 3").
# For identical colours, run hcl.colors(4, "Dark 3") in R and paste the hex codes here.
CATEGORY_PALETTE = ["#E16A86", "#909800", "#00AD9A", "#9183E6", "#D87700", "#00A3D3"]

METHOD_NAMES = [
    "Current: 5 nearest shoes", "3 nearest shoes", "9 nearest shoes",
    "Closer shoes count more (9 shoes)", "Standardized PCs", "Standardized + 5-check",
    "One-vs-rest (2 PCs per category)",
]
METHOD_GROUPS = {
    "Current: 5 nearest shoes": "Current method",
    "3 nearest shoes": "Change the vote",
    "9 nearest shoes": "Change the vote",
    "Closer shoes count more (9 shoes)": "Change the vote",
    "Standardized PCs": "Listen to the small PCs",
    "Standardized + 5-check": "Listen to the small PCs",
    "One-vs-rest (2 PCs per category)": "Use only each category's best PCs",
}
LOST_EXAMPLES = [("Boots", 1142), ("Sandals", 116)]   # a typical boot, and a sandal that turns into a boot
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTH_DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]

# Explain PCA: the R "Dark" palette used on the score maps is the same as the badges
CMAP_SIGNED = LinearSegmentedColormap.from_list(
    "pca_signed", ["#245A9C", "#FFFFFF", "#C64342"], N=201)   # blue = negative, red = positive

# ==============================================================================
# STYLE (the R app's bslib theme, in CSS)
# ==============================================================================
CSS = """
<style>
.stApp { background: #F8F4EF; }
.block-container { padding-top: 1.2rem; }
.cat-badge { display:inline-block; padding:2px 10px; border-radius:999px; color:#FFFFFF;
             font-size:.85rem; font-weight:600; margin-right:4px; }
.shoe-caption { color:#576574; font-size:.93rem; }
.xp-question { color:#576574; font-size:.85rem; font-weight:700; text-transform:uppercase;
               letter-spacing:.05em; margin:4px 0 2px; }
.xp-answer { background:#F3EAE0; border-left:6px solid #8B5E3C; border-radius:10px;
             padding:14px 18px; margin:6px 0 18px; font-size:1.15rem; font-weight:650; color:#4A3222; }
.xp-reading { background:#FBF8F4; border:1px solid #E5D8CA; border-radius:10px;
              padding:12px 16px; margin:8px 0 22px; color:#4A3222; }
.xp-reading ul, .xp-learned ul, .d2-why ul { margin-bottom:0; padding-left:1.2rem; }
.xp-learned { background:#FAF1E4; border-left:6px solid #C9A27E; border-radius:10px;
              padding:14px 18px; margin-top:8px; font-size:1.05rem; color:#4A3222; }
.xp-label { display:block; font-size:.78rem; font-weight:700; text-transform:uppercase;
            letter-spacing:.06em; margin-bottom:6px; color:#7A5C45; }
.xp-findings { font-size:1.08rem; color:#4A3222; padding-left:1.4rem; }
.xp-findings li { margin-bottom:6px; }
.d2-question { font-size:1.3rem; font-weight:750; color:#1F2D3A; background:#FFFFFF;
               border:2px solid #1F2D3A; border-radius:12px; padding:12px 18px; margin:4px 0 18px; }
.d2-why { background:#FBF8F4; border-left:4px solid #7A5C45; border-radius:8px;
          padding:10px 14px; margin:6px 0 12px; color:#4A3222; }
.d2-title { font-size:2rem; font-weight:800; color:#4A3222; line-height:1.25; margin:4px 0 8px; }
.d2-subtitle { font-size:1.05rem; color:#576574; margin-bottom:4px; }
.d2-tab-insight { border:2px solid #C9A27E; background:#FBF6EF; border-radius:14px; padding:12px 18px; }
.d2-insight-headline { font-size:1.2rem; font-weight:650; color:#4A3222; margin:4px 0 14px; }
.vbox { background:#FFFFFF; border-radius:14px; box-shadow:0 2px 10px rgba(92,58,33,.08);
        padding:14px 16px; min-height:96px; margin-bottom:8px; }
.vbox .vt { font-size:.9rem; opacity:.9; }
.vbox .vv { font-size:1.6rem; font-weight:700; line-height:1.3; }
.vbox .vs { font-size:.85rem; opacity:.9; }
.card-box { background:#FFFFFF; border-radius:14px; box-shadow:0 2px 10px rgba(92,58,33,.08);
            padding:14px 18px; margin-bottom:12px; }
.card-box h4 { margin-top:0; }
.insight-box { background:#FBF6EF; border:2px solid #C9A27E; border-radius:14px; padding:14px 18px; margin-bottom:14px; }
.insight-box .lab { font-size:.8rem; font-weight:700; text-transform:uppercase; color:#8B5E3C; }
.insight-box .head { font-size:1.2rem; font-weight:700; color:#4A3222; margin:4px 0 8px; }
.legend-sw { display:inline-block; width:14px; height:14px; margin-right:6px;
             border:1px solid #b8c4cc; border-radius:3px; vertical-align:-2px; }
.d1-method-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:12px; margin-top:10px; }
.d1-method-grid > div { padding:12px; background:#FBF8F4; border-radius:8px; }
table.pt { border-collapse:collapse; width:100%; font-size:.93rem; margin:8px 0 14px; }
table.pt th, table.pt td { border-bottom:1px solid #E5D8CA; padding:6px 8px; text-align:left;
                           vertical-align:top; color:#2B2B2B; }
table.pt th { background:#F3EAE0; color:#4A3222; }
.f1-warn { background:#fff7e0; border:1px solid #f0c060; border-radius:10px; padding:8px 12px; margin:8px 0; }
</style>
"""

_plot_counter = 0


# ==============================================================================
# SMALL HTML HELPERS
# ==============================================================================
def esc(x):
    return _html.escape(str(x))


def pct(x, digits=0):
    return f"{100 * x:.{digits}f}%"


def badge(cat, colors):
    return f'<span class="cat-badge" style="background:{colors[cat]};">{esc(cat)}</span>'


def badges(cats, colors):
    return " ".join(badge(c, colors) for c in cats)


def vbox(title, value, sub="", bg="#FFFFFF", fg="#4A3222"):
    return (f'<div class="vbox" style="background:{bg};color:{fg}">'
            f'<div class="vt">{esc(title)}</div><div class="vv">{value}</div>'
            f'<div class="vs">{sub}</div></div>')


def html_block(cls, body):
    st.markdown(f'<div class="{cls}">{body}</div>', unsafe_allow_html=True)


def question(text):
    html_block("xp-question", text)


def answer(text):
    html_block("xp-answer", text)


def reading(items):
    lis = "".join(f"<li>{i}</li>" for i in items)
    html_block("xp-reading", f'<span class="xp-label">What this graph shows</span><ul>{lis}</ul>')


def learned(body):
    html_block("xp-learned", f'<span class="xp-label">What we learned</span>{body}')


def d2_question(text):
    html_block("d2-question", f"Q. {text}")


def d2_why(body):
    html_block("d2-why", body)


def html_table(headers, rows, cls="pt"):
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def show_plot(fig, height=None):
    global _plot_counter
    _plot_counter += 1
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False},
                    key=f"plot_{_plot_counter}")


def show_fig(fig):
    st.pyplot(fig)
    plt.close(fig)


# ==============================================================================
# 1. PCA BACKEND (same steps as the R app)
# ==============================================================================
def read_png_vector(path):
    """One catalogue photo -> 4,096 grey values 0-255, column by column (as R does)."""
    img = Image.open(path)
    if img.mode in ("P", "PA"):
        img = img.convert("RGBA")
    arr = np.asarray(img, dtype=np.float64) / 255.0
    if arr.ndim == 3:
        arr = (0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
               if arr.shape[2] >= 3 else arr[:, :, 0])
    return np.round(np.clip(arr, 0, 1) * 255).flatten(order="F")


def image_to_vector(img, flip=False):
    """Uploaded PNG/JPG -> the same 4,096 numbers: grey, white background, square, 64 x 64."""
    if img.mode in ("P", "PA"):
        img = img.convert("RGBA")
    arr = np.asarray(img, dtype=np.float64) / 255.0
    if arr.ndim == 2:
        arr = arr[:, :, None]
    ch = arr.shape[2]
    gray = (0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
            if ch >= 3 else arr[:, :, 0])
    if ch in (2, 4):                                # transparent parts become white
        alpha = arr[:, :, ch - 1]
        gray = gray * alpha + (1 - alpha)
    h, w = gray.shape
    side = max(h, w)
    sq = np.ones((side, side))
    r0, c0 = (side - h) // 2, (side - w) // 2      # pad to a square with white
    sq[r0:r0 + h, c0:c0 + w] = gray
    if side >= IMAGE_SIDE:                          # shrink by averaging blocks of pixels
        grp = np.ceil(np.arange(1, side + 1) * IMAGE_SIDE / side).astype(int) - 1
        temp = np.stack([sq[grp == i].mean(axis=0) for i in range(IMAGE_SIDE)])
        small = np.stack([temp[:, grp == j].mean(axis=1) for j in range(IMAGE_SIDE)], axis=1)
    else:                                           # enlarge a tiny image
        idx = np.ceil(np.arange(1, IMAGE_SIDE + 1) * side / IMAGE_SIDE).astype(int) - 1
        small = sq[np.ix_(idx, idx)]
    if flip:
        small = small[:, ::-1]
    return np.round(np.clip(small, 0, 1) * 255).flatten(order="F")


def vote_codes(C, n_cat):
    """Majority vote per row. C = (n x k) class codes, nearest neighbour first.
    Ties go to the class whose neighbour is nearest (same rule as the R app)."""
    n = C.shape[0]
    counts = np.zeros((n, n_cat), dtype=int)
    for j in range(C.shape[1]):
        counts[np.arange(n), C[:, j]] += 1
    tied = counts == counts.max(axis=1, keepdims=True)
    in_tied = np.take_along_axis(tied, C, axis=1)
    return C[np.arange(n), np.argmax(in_tied, axis=1)]


def sq_dist(M):
    sq = (M ** 2).sum(axis=1)
    D = sq[:, None] + sq[None, :] - 2.0 * (M @ M.T)
    np.fill_diagonal(D, np.inf)                     # a shoe cannot be its own neighbour
    return D


def compute_loo(S, truth, n_cat, k_max):
    """Leave-one-out accuracy of the 5-nearest-shoes vote, for every K from 1 to K_MAX."""
    n = S.shape[0]
    D2 = np.zeros((n, n))
    overall = np.zeros(k_max)
    by_cat = np.zeros((k_max, n_cat))
    for k in range(k_max):
        D2 += (S[:, k][:, None] - S[:, k][None, :]) ** 2
        np.fill_diagonal(D2, np.inf)
        nbrs = np.argsort(D2, axis=1, kind="stable")[:, :NEIGHBORS]
        pred = vote_codes(truth[nbrs], n_cat)
        correct = pred == truth
        overall[k] = correct.mean()
        for j in range(n_cat):
            by_cat[k, j] = correct[truth == j].mean()
    return overall, by_cat


def compute_methods(scores, truth, n_cat, best_t, K):
    """Accuracy of the ideas in Explain PCA tab 4, at the best K."""
    S = scores[:, :K]
    n = S.shape[0]

    def knn(D, k=NEIGHBORS):
        return np.argsort(D, axis=1, kind="stable")[:, :k]

    def weighted_vote(D, k=9):                      # closer shoes count more
        nb = knn(D, k)
        out = np.empty(n, dtype=int)
        for i in range(n):
            w = 1.0 / np.sqrt(np.maximum(D[i, nb[i]], 1e-9))
            s = np.bincount(truth[nb[i]], weights=w, minlength=n_cat)
            out[i] = int(np.argmax(s))              # first max = alphabetical, as in R
        return out

    D_raw = sq_dist(S)
    Z = S / S.std(axis=0, ddof=1)
    preds = {}
    preds[METHOD_NAMES[0]] = vote_codes(truth[knn(D_raw, 5)], n_cat)
    preds[METHOD_NAMES[1]] = vote_codes(truth[knn(D_raw, 3)], n_cat)
    preds[METHOD_NAMES[2]] = vote_codes(truth[knn(D_raw, 9)], n_cat)
    preds[METHOD_NAMES[3]] = weighted_vote(D_raw, 9)
    preds[METHOD_NAMES[4]] = vote_codes(truth[knn(sq_dist(Z), 5)], n_cat)

    # 5-check: assume each category, give its top 2 PCs 3 times the weight
    runs_D, runs_nb = {}, {}
    for c in range(n_cat):
        w = np.ones(K)
        top = best_t[:, c]
        w[top[top < K]] = 3.0
        D = sq_dist(Z * np.sqrt(w))
        runs_D[c] = D
        runs_nb[c] = knn(D, 5)
    current = preds[METHOD_NAMES[0]]
    p5 = np.empty(n, dtype=int)
    for i in range(n):
        votes = np.array([np.sum(truth[runs_nb[c][i]] == c) for c in range(n_cat)])
        tied = np.flatnonzero(votes == votes.max())
        if len(tied) == 1:
            p5[i] = tied[0]
        elif current[i] in tied:
            p5[i] = current[i]
        else:
            mins = [runs_D[c][i, truth == c].min() for c in tied]
            p5[i] = tied[int(np.argmin(mins))]
    preds[METHOD_NAMES[5]] = p5

    # One-vs-rest: each category uses only its own top 2 PCs
    share = np.zeros((n, n_cat))
    for c in range(n_cat):
        top = best_t[:, c]
        top = top[top < K]
        nb = knn(sq_dist(Z[:, top]), 5)
        share[:, c] = np.mean(truth[nb] == c, axis=1)
    preds[METHOD_NAMES[6]] = np.argmax(share, axis=1)

    acc = np.zeros((len(METHOD_NAMES), 1 + n_cat))
    for r, name in enumerate(METHOD_NAMES):
        p = preds[name]
        acc[r, 0] = np.mean(p == truth)
        for c in range(n_cat):
            acc[r, c + 1] = np.mean(p[truth == c] == c)
    return acc


def plot_shoe(vec, title="", signed=False, bottom="", bound=None, title_color="black", ax=None):
    """Draw one 64 x 64 image the way the R app's plot_shoe() does."""
    m = np.asarray(vec, dtype=float).reshape((IMAGE_SIDE, IMAGE_SIDE), order="F")
    if signed:
        b = bound if bound is not None else float(np.max(np.abs(vec)))
        if not np.isfinite(b) or b == 0:
            b = 1.0
        cmap, lo, hi = CMAP_SIGNED, -b, b
    else:
        cmap, lo, hi = "gray", 0, 255
    ax.imshow(m, cmap=cmap, vmin=lo, vmax=hi, aspect="equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    if title:
        ax.set_title(title, fontsize=9.5, color=title_color)
    if bottom:
        ax.set_xlabel(bottom, fontsize=8.5)


def shoe_row(items, per=(2.5, 2.9)):
    """Several shoe images side by side (R's par(mfrow = c(1, n)))."""
    n = len(items)
    fig, axes = plt.subplots(1, n, figsize=(per[0] * n, per[1]), dpi=110, squeeze=False)
    for ax, it in zip(axes[0], items):
        plot_shoe(ax=ax, **it)
    fig.tight_layout(pad=0.5)
    return fig


@st.cache_resource(show_spinner="Loading shoe catalogue and computing PCA ...")
def load_pca():
    meta = pd.read_csv(CATALOGUE_CSV, encoding="utf-8-sig")
    meta.columns = [str(c).strip().lower() for c in meta.columns]
    id_col = "id" if "id" in meta.columns else meta.columns[0]
    cat_col = "category" if "category" in meta.columns else next(
        (c for c in meta.columns if "cat" in c), meta.columns[1])
    meta = meta.rename(columns={id_col: "id", cat_col: "category"})
    meta["id"] = meta["id"].astype(int)
    meta["category"] = meta["category"].astype(str).str.strip()
    ids = meta["id"].to_numpy()
    cats = meta["category"].to_numpy()
    cat_levels = sorted(meta["category"].unique().tolist())
    cat_index = {c: i for i, c in enumerate(cat_levels)}
    truth = np.array([cat_index[c] for c in cats])
    n_cat = len(cat_levels)
    cat_colors = {c: CATEGORY_PALETTE[i % len(CATEGORY_PALETTE)] for i, c in enumerate(cat_levels)}

    if PCA_FILE.exists():
        z = np.load(PCA_FILE)
        X, x_bar, loadings = z["X"], z["x_bar"], z["loadings"]
        scores, var_exp = z["scores"], z["var_explained"]
    else:
        X = np.vstack([read_png_vector(CATALOGUE_DIR / f"{i:04d}.png") for i in ids])
        x_bar = X.mean(axis=0)
        centered = X - x_bar
        n_pcs = min(MAX_PCS, X.shape[0] - 1, X.shape[1])
        _, s, vt = np.linalg.svd(centered, full_matrices=False)
        loadings = vt[:n_pcs].T
        scores = centered @ loadings
        var_exp = 100 * s[:n_pcs] ** 2 / np.sum(s ** 2)
        np.savez_compressed(PCA_FILE, X=X, x_bar=x_bar, loadings=loadings,
                            scores=scores, var_explained=var_exp)
    k_max = loadings.shape[1]

    if LOO_FILE.exists():
        z = np.load(LOO_FILE)
        loo_overall, loo_by_cat = z["overall"], z["by_cat"]
    else:
        loo_overall, loo_by_cat = compute_loo(scores, truth, n_cat, k_max)
        np.savez_compressed(LOO_FILE, overall=loo_overall, by_cat=loo_by_cat)
    best_k = int(np.argmax(loo_overall)) + 1

    # Welch |t| of every category against the rest, on PC1..PC10
    disc = min(DISC_PCS, k_max)
    pc_t = np.zeros((disc, n_cat))
    for c in range(n_cat):
        is_c = truth == c
        for p in range(disc):
            pc_t[p, c] = abs(stats.ttest_ind(scores[is_c, p], scores[~is_c, p],
                                             equal_var=False).statistic)
    best_t = np.stack([np.argsort(-pc_t[:, c], kind="stable")[:2] for c in range(n_cat)], axis=1)

    methods_acc = None
    if METHODS_FILE.exists():
        z = np.load(METHODS_FILE)
        if int(z["K"]) == best_k and list(z["names"]) == METHOD_NAMES:
            methods_acc = z["acc"]
    if methods_acc is None:
        methods_acc = compute_methods(scores, truth, n_cat, best_t, best_k)
        np.savez_compressed(METHODS_FILE, K=best_k, names=np.array(METHOD_NAMES), acc=methods_acc)

    xc_sq = ((X - x_bar) ** 2).sum(axis=1)
    cum = np.cumsum(scores ** 2, axis=1)
    lost_share = np.sqrt(np.maximum(0.0, 1 - cum / xc_sq[:, None]))
    lost_by_cat = np.stack([lost_share[truth == c].mean(axis=0) for c in range(n_cat)], axis=1)

    cat_diff = np.stack([X[truth == c].mean(axis=0) - x_bar for c in range(n_cat)])
    best_pair, best_r = (0, 1), -np.inf
    for a, b in itertools.combinations(range(n_cat), 2):
        r = np.corrcoef(cat_diff[a], cat_diff[b])[0, 1]
        if r > best_r:
            best_pair, best_r = (a, b), r

    return dict(
        ids=ids, cats=cats, cat_levels=cat_levels, truth=truth, n_cat=n_cat,
        cat_colors=cat_colors, row_of={int(i): r for r, i in enumerate(ids)},
        X=X, x_bar=x_bar, loadings=loadings, scores=scores, var_explained=var_exp,
        k_max=k_max, loo_overall=loo_overall, loo_by_cat=loo_by_cat, best_k=best_k,
        pc_t=pc_t, best_t=best_t, methods_acc=methods_acc,
        lost_share=lost_share, lost_by_cat=lost_by_cat, cat_diff=cat_diff,
        most_alike=(best_pair, float(best_r)),
    )


def find_similar(P, vec, K, exclude_id=None):
    V = P["loadings"][:, :K]
    q = (vec - P["x_bar"]) @ V
    d2 = ((P["scores"][:, :K] - q) ** 2).sum(axis=1)
    if exclude_id is not None and int(exclude_id) in P["row_of"]:
        d2[P["row_of"][int(exclude_id)]] = np.inf
    nearest = np.argsort(d2, kind="stable")[:NEIGHBORS]
    codes = P["truth"][nearest][None, :]
    pred_code = vote_codes(codes, P["n_cat"])[0]
    return dict(rows=nearest, dist=np.round(np.sqrt(d2[nearest]), 2),
                pred=P["cat_levels"][pred_code], q=q)


def reconstruct(P, vec, K):
    V = P["loadings"][:, :K]
    return P["x_bar"] + V @ ((vec - P["x_bar"]) @ V)


def detail_lost(P, vec, K):
    xc = vec - P["x_bar"]
    s = P["loadings"][:, :K].T @ xc
    return float(np.sqrt(max(0.0, 1 - np.sum(s ** 2) / np.sum(xc ** 2))))


# ==============================================================================
# 2. DATA 2 BACKEND: INCHEON AIRPORT ROUTES (same logic as the R app)
# ==============================================================================
D2_CARRIERS = ["Korean LCC", "Korean full-service", "Foreign airlines"]
D2_CARRIER_COLORS = {"Korean LCC": "#E76F51", "Korean full-service": "#264653", "Foreign airlines": "#A8B5BF"}
D2_REGIONS = ["Americas", "Europe", "China", "Japan", "Southeast Asia", "Northeast Asia"]
D2_NORMAL_YEARS = [2018, 2019, 2024, 2025]
D2_SHARE_YEARS = [2018, 2019, 2023, 2024, 2025]
D2_SCATTER_GROUPS = ["Korean LCC (all regions)", "Korean full-service (all regions)",
                     "Foreign airlines (all regions)", "Korean full-service, Americas"]
D2_GROUP_COLORS = {"Korean LCC (all regions)": "#E76F51", "Korean full-service (all regions)": "#264653",
                   "Foreign airlines (all regions)": "#A8B5BF", "Korean full-service, Americas": "#457B9D"}
D2_GROUP_CARRIER = {"Korean LCC (all regions)": "Korean LCC",
                    "Korean full-service (all regions)": "Korean full-service",
                    "Foreign airlines (all regions)": "Foreign airlines",
                    "Korean full-service, Americas": "Korean full-service"}


def days_in(y, m):
    return MONTH_DAYS[m - 1] + (1 if (m == 2 and y % 4 == 0) else 0)


def month_ranges(ms):
    """Consecutive months as ranges, e.g. 'Sep-Oct'. Wraps Dec -> Jan, as the R app does."""
    ms = sorted(set(int(m) for m in ms))
    if not ms:
        return "none"
    if len(ms) == 12:
        return "all year"
    s = set(ms)
    nxt = lambda x: x % 12 + 1
    prv = lambda x: (x - 2) % 12 + 1
    starts = [m for m in range(1, 13) if m in s and prv(m) not in s]
    parts = []
    for st_m in starts:
        en = st_m
        while nxt(en) in s and nxt(en) != st_m:
            en = nxt(en)
        parts.append(MONTHS[st_m - 1] if en == st_m else f"{MONTHS[st_m - 1]}–{MONTHS[en - 1]}")
    return ", ".join(parts)


@st.cache_data(show_spinner="Loading Data 2 (Incheon airport routes) ...")
def load_routes():
    R = pd.read_csv(ROUTES_FILE, encoding="utf-8")
    R["carrier"] = np.where(R["airline_group"].isin(D2_CARRIERS[:2]),
                            R["airline_group"], "Foreign airlines")
    return R


def _slope(df):
    b, a = np.polyfit(np.log(df["pax_idx"].to_numpy()), np.log(df["fl_idx"].to_numpy()), 1)
    return float(b), float(a)


def _monthly(R, r, c, years=(2025,)):
    s = R[(R.region == r) & (R.carrier == c) & (R.year.isin(list(years)))]
    m = s.groupby(["year", "month"], as_index=False).agg(
        passengers=("passengers", "sum"), transfer=("transfer", "sum"), flights=("flights", "sum"))
    m["share"] = m["transfer"] / (m["passengers"] + m["transfer"])
    return m


def _total_year(R, r, c):
    """Passengers per day, local only and local + transfer, per year (2018-2025)."""
    s = R[(R.region == r) & (R.carrier == c) & (R.year.isin(D2_SHARE_YEARS))]
    m = s.groupby(["year", "month"], as_index=False).agg(l=("passengers", "sum"), t=("transfer", "sum"))
    dd = np.array([days_in(y, mo) for y, mo in zip(m.year, m.month)])
    m["l"] = m["l"] / dd
    m["a"] = m["l"] + m["t"] / dd
    rows = []
    for y, g in m.groupby("year"):
        if len(g) != 12 or g["l"].sum() <= 0:
            continue
        li = g["l"] / g["l"].mean()
        ai = g["a"] / g["a"].mean()
        q = g["month"].isin([1, 2, 3]).to_numpy()
        rows.append(dict(year=int(y), sd_l=li.std(ddof=1), sd_a=ai.std(ddof=1),
                         q_l=li[q].mean() - 1, q_a=ai[q].mean() - 1))
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def build_d2(R):
    out = {}
    # Tab 1: demand by month in the normal years (per day; Japan 2019 left out)
    sub = R[R.year.isin(D2_NORMAL_YEARS) & R.region.isin(D2_REGIONS)
            & ~((R.region == "Japan") & (R.year == 2019))]
    d = sub.groupby(["region", "year", "month"], as_index=False)["passengers"].sum()
    d["p"] = d["passengers"] / np.array([days_in(y, m) for y, m in zip(d.year, d.month)])
    d["idx"] = d["p"] / d.groupby(["region", "year"])["p"].transform("mean")
    avg = d.groupby(["region", "month"], as_index=False).agg(
        idx=("idx", "mean"), lo=("idx", "min"), hi=("idx", "max"))
    season = []
    for r in D2_REGIONS:
        w = d[d.region == r].pivot(index="month", columns="year", values="idx").sort_index()
        cm = np.corrcoef(w.values.T)
        iu = np.triu_indices_from(cm, k=1)
        a = avg[avg.region == r].sort_values("month")
        iv, mv = a["idx"].to_numpy(), a["month"].to_numpy()
        season.append(dict(
            region=r, ratio=float(iv.max() / iv.min()), r=float(cm[iu].mean()),
            years=int(w.shape[1]),
            busy=month_ranges([m for m, v in zip(mv, iv) if v >= 1.10]),
            quiet=month_ranges([m for m, v in zip(mv, iv) if v <= 0.90]),
            peak=int(mv[np.argmax(iv)]), peak_pct=float(iv.max() - 1),
            low=int(mv[np.argmin(iv)]), low_pct=float(iv.min() - 1)))
    out["demand_avg"] = avg
    out["season"] = pd.DataFrame(season).sort_values("ratio", ascending=False).reset_index(drop=True)

    # Tab 2: supply response. Routes flown in at least 12 of the 18 recorded months
    cnt = (R[(R.year >= 2025) & (R.flights > 0) & (R.passengers > 0)]
           .groupby(["airline", "airport"]).size().reset_index(name="n"))
    cnt = cnt[cnt.n >= 12][["airline", "airport"]]
    rm = (R[(R.year == 2025) & (R.flights > 0) & (R.passengers > 0)]
          .merge(cnt, on=["airline", "airport"], how="inner").copy())
    g = rm.groupby(["airline", "airport"])
    rm["pax_idx"] = rm["passengers"] / g["passengers"].transform("mean")
    rm["fl_idx"] = rm["flights"] / g["flights"].transform("mean")
    out["rm25"] = rm

    resp = {}
    for c in D2_CARRIERS:
        resp[("All regions", c)] = _slope(rm[rm.carrier == c])[0]
    for r in D2_REGIONS:
        for c in D2_CARRIERS:
            s = rm[(rm.region == r) & (rm.carrier == c)]
            if len(s) >= 100:
                resp[(r, c)] = _slope(s)[0]
    out["resp"] = resp

    # Tab 3: transfer share by airline type, and the transfer buffer
    tt = (R[(R.year == 2025) & R.region.isin(D2_REGIONS)]
          .groupby(["region", "carrier"]).agg(passengers=("passengers", "sum"),
                                              transfer=("transfer", "sum"),
                                              flights=("flights", "sum")).reset_index())
    tt["share"] = tt["transfer"] / (tt["passengers"] + tt["transfer"])
    out["transfer_type"] = tt[tt.flights >= 2000].reset_index(drop=True)
    ta = R[R.year == 2025].groupby("carrier").agg(p=("passengers", "sum"), t=("transfer", "sum"))
    out["transfer_all"] = (ta["t"] / (ta["p"] + ta["t"])).to_dict()
    am = R[(R.year == 2025) & (R.region == "Americas")]
    out["am_fsc_flight_share"] = float(am.loc[am.carrier == "Korean full-service", "flights"].sum()
                                       / am["flights"].sum())

    buf = []
    for r in D2_REGIONS:
        for c in D2_CARRIERS:
            m = _monthly(R, r, c, (2025,))
            if len(m) < 12 or m["flights"].sum() < 2000:
                continue
            od = m["passengers"] / m["flights"]
            al = (m["passengers"] + m["transfer"]) / m["flights"]
            sd_od = float((od / od.mean()).std(ddof=1))
            sd_al = float((al / al.mean()).std(ddof=1))
            buf.append(dict(region=r, carrier=c, sd_od=sd_od, sd_all=sd_al,
                            corr=float(np.corrcoef(m["passengers"], m["transfer"])[0, 1]),
                            flights=int(m["flights"].sum()),
                            label=f"{r} · {c}", removed=1 - sd_al / sd_od))
    out["buffer"] = pd.DataFrame(buf)

    tot = []
    for r in D2_REGIONS:
        for c in D2_CARRIERS:
            d2y = _total_year(R, r, c)
            if d2y.empty:
                continue
            s = R[(R.region == r) & (R.carrier == c) & R.year.isin(d2y.year.tolist())]
            pax = (s["passengers"] + s["transfer"]).sum() / max(len(d2y), 1)
            if len(d2y) < 3 or pax < 300000:
                continue
            tot.append(dict(region=r, carrier=c, years=len(d2y),
                            sd_l=float(d2y.sd_l.mean()), sd_a=float(d2y.sd_a.mean()),
                            removed=1 - float(d2y.sd_a.mean()) / float(d2y.sd_l.mean()),
                            label=f"{r} · {c}"))
    out["total_all"] = pd.DataFrame(tot)
    out["total_am_fsc"] = _total_year(R, "Americas", "Korean full-service")

    # Key numbers used in the text
    s_am = _monthly(R, "Americas", "Korean full-service", tuple(D2_SHARE_YEARS))
    out["share_am_fsc"] = s_am
    out["key"] = dict(
        resp_lcc=resp[("All regions", "Korean LCC")],
        resp_fsc_am=resp.get(("Americas", "Korean full-service"), float("nan")),
        tot_sd_l=float(out["total_am_fsc"].sd_l.mean()),
        tot_sd_a=float(out["total_am_fsc"].sd_a.mean()),
        tot_years=len(out["total_am_fsc"]),
        off_mean=float(s_am.loc[s_am.month.isin([1, 2, 3]), "share"].mean()),
        peak_mean=float(s_am.loc[s_am.month.isin([9, 10]), "share"].mean()),
    )

    # Tab 4: the supply response computed three ways
    checks = []
    for gname in D2_SCATTER_GROUPS:
        sub_df = scatter_group(rm, gname)
        if gname == "Korean full-service, Americas":
            agg = _monthly(R, "Americas", "Korean full-service", (2025,))
        else:
            agg = (R[(R.year == 2025) & (R.carrier == D2_GROUP_CARRIER[gname])]
                   .groupby("month", as_index=False).agg(passengers=("passengers", "sum"),
                                                         flights=("flights", "sum")))
        agg = agg.assign(pax_idx=agg["passengers"] / agg["passengers"].mean(),
                         fl_idx=agg["flights"] / agg["flights"].mean())
        checks.append(dict(group=gname, check="Main result (route by route)", slope=_slope(sub_df)[0]))
        checks.append(dict(group=gname, check="Without holiday months",
                           slope=_slope(sub_df[~sub_df.month.isin([1, 2, 10])])[0]))
        checks.append(dict(group=gname, check="All routes added up",
                           slope=_slope(agg)[0]))
    out["checks"] = pd.DataFrame(checks)
    return out


# ==============================================================================
# 3. DATA 1 BACKEND (reads the exported cache, same keys as the current app)
# ==============================================================================
@st.cache_data(show_spinner="Loading Data 1 (K-pop & Billboard lyrics) ...")
def load_d1():
    found = [d for d in D1_CACHE_CANDIDATES if (d / "meta.json").exists()]
    if not found:
        return None
    cache = found[0]
    f = cache / "meta.json"

    def rd(name, **kw):
        p = cache / name
        return pd.read_csv(p, **kw) if p.exists() else None

    return {
        "meta": json.loads(f.read_text(encoding="utf-8")),
        "songs_B": rd("songs_B.csv"), "songs_M": rd("songs_M.csv"),
        "enM": rd("songs_enM.csv").values, "koM": rd("songs_koM.csv").values,
        "sc_songs": rd("sc_songs.csv"), "dict": rd("dict.csv"),
        "conv_tab": rd("conv_tab.csv"), "moved_tab": rd("moved_tab.csv"),
        "cf": rd("cf.csv"), "cfemo": rd("cfemo.csv"), "engbuck": rd("engbuck.csv"),
        "link_cov": rd("link_cov.csv"), "link_eng": rd("link_eng.csv"),
        "engemo_prof": rd("engemo_prof.csv", index_col=0),
        "bucket_prof": rd("bucket_prof.csv", index_col=0),
    }


def billboard_recs(QB, CM, idx):
    """Feature 2: the 5 K-pop songs with the most similar emotion mix (R: rec())."""
    p = QB[idx]
    t = int(np.argmax(p))
    sim = (CM @ p) / (np.linalg.norm(CM, axis=1) * np.linalg.norm(p))
    cand = np.flatnonzero(np.argmax(CM, axis=1) == t)
    picks = list(cand[np.argsort(-sim[cand], kind="stable")][:5])
    fb = [False] * len(picks)
    if len(picks) < 5:
        cs = set(cand.tolist())
        others = [i for i in np.argsort(-sim, kind="stable") if i not in cs][:5 - len(picks)]
        picks += others
        fb += [True] * len(others)
    return dict(p=p, t=t, sim=sim, cand=cand, picks=np.array(picks), fb=fb)


# ==============================================================================
# UI: PCA TAB
# ==============================================================================
def set_k(v):
    st.session_state["K"] = int(v)


def load_tie(tid):
    st.session_state["K"] = 20
    st.session_state["cat_id"] = int(tid)


def render_shoe_search(P, K, cat_id):
    cl, colors, cats = P["cat_levels"], P["cat_colors"], P["cats"]
    hit = np.flatnonzero(P["ids"] == int(cat_id))
    if len(hit) == 0:
        st.error("Catalogue ID not found.")
        return
    q_row = int(hit[0])
    q_vec = P["X"][q_row]
    actual = cats[q_row]
    res = find_similar(P, q_vec, K, exclude_id=cat_id)
    pred = res["pred"]
    correct = pred.lower() == actual.lower()
    best_id = int(P["ids"][res["rows"][0]])

    html_block("shoe-caption", f"<b>Category colors:</b> {badges(cl, colors)}")
    b = st.columns(4)
    with b[0]:
        st.markdown(vbox("Predicted category", badge(pred, colors), bg=colors[pred], fg="#FFFFFF"),
                    unsafe_allow_html=True)
    with b[1]:
        st.markdown(vbox("Actual category", badge(actual, colors), bg=colors[actual], fg="#FFFFFF"),
                    unsafe_allow_html=True)
    with b[2]:
        st.markdown(vbox("Result", "Correct" if correct else "Incorrect",
                         bg="#FFFFFF", fg="#2E9E5B" if correct else "#D64545"), unsafe_allow_html=True)
    with b[3]:
        st.markdown(vbox("Nearest distance", f"{res['dist'][0]:.1f}",
                         f"ID {best_id} at K = {K}"), unsafe_allow_html=True)

    st.divider()
    left, right = st.columns([5, 7])
    with left:
        st.subheader("Best Match")
        bm = res["rows"][0]
        show_fig(shoe_row([dict(vec=P["X"][bm], title=f"Catalogue ID {best_id}")], per=(3.2, 3.2)))
    with right:
        st.subheader("Top 5 Similar Shoes")
        rows = []
        for j in range(NEIGHBORS):
            r = res["rows"][j]
            rows.append([j + 1, int(P["ids"][r]), badge(cats[r], colors), f"{res['dist'][j]:.2f}"])
        html_block("shoe-caption", html_table(["Rank", "ID", "Category", "Distance"], rows))
        top_cats = [cats[r] for r in res["rows"]]
        uniq = list(dict.fromkeys(top_cats))
        counts = {c: top_cats.count(c) for c in uniq}
        max_n = max(counts.values())
        tied = [c for c in uniq if counts[c] == max_n]
        votes_html = " &nbsp; ".join(f"{badge(c, colors)} <b>{counts[c]}</b>" for c in uniq)
        st.markdown(f"**Votes:** {votes_html}", unsafe_allow_html=True)
        if len(tied) > 1:
            st.caption(f"Tie between {' and '.join(tied)} ({max_n} votes each). {pred} is chosen because "
                       f"its closest shoe is at rank #{top_cats.index(pred) + 1}, ahead of the other tied categories.")
        else:
            st.caption(f"{pred} has the most votes ({max_n} of {NEIGHBORS}).")

    st.subheader("Top 5 Nearest Neighbors")
    show_fig(shoe_row([dict(vec=P["X"][res["rows"][j]],
                            title=f"#{j + 1} ID {int(P['ids'][res['rows'][j]])}\n{cats[res['rows'][j]]}",
                            bottom=f"Distance = {res['dist'][j]:.2f}") for j in range(NEIGHBORS)]))
    st.caption("Distance = Euclidean distance to the selected shoe using its first K PC scores "
               "(smaller = more similar).")

    with st.expander("How are the distance and the predicted category decided?"):
        st.markdown("1. **Distance:** Every shoe is turned into K numbers (its PC scores). The distance "
                    "between the selected shoe ($q$) and a catalogue shoe ($s$) is the straight-line "
                    "(Euclidean) distance between their K scores:")
        st.latex(r"d(q, s) = \sqrt{\sum_{k=1}^{K} (q_k - s_k)^2}")
        st.markdown("A smaller distance means a more similar shoe. The selected shoe itself is left out, "
                    "so it cannot match itself. Because only the first K scores are used, the distances "
                    "and even the ranking can change when you move the K slider.")
        st.markdown("2. **Majority vote:** The 5 nearest shoes each vote for their own category, and the "
                    "category with the most votes is the prediction.")
        st.markdown("3. **Tie-break:** If two categories get the same number of votes, the one whose shoe "
                    "appears first in the ranking (i.e., the closest shoe) wins.")
        html_block("shoe-caption", html_table(
            ["Top 5 categories (rank 1 → 5)", "Votes", "Prediction"],
            [["Shoes, Shoes, Slippers, Boots, Boots", "Shoes 2 · Boots 2 · Slippers 1",
              "Shoes (tied with Boots, but Shoes is at rank 1)"],
             ["Slippers, Boots, Shoes, Shoes, Boots", "Boots 2 · Shoes 2 · Slippers 1",
              "Boots (first tied shoe is at rank 2; Slippers is closest but has only 1 vote)"]]))
        html_block("shoe-caption", "Illustrative examples. For real tied votes, click ID 26 or ID 43 "
                                   "under 'Try a tied vote' in the sidebar.")
        if DISTANCE_IMG.exists():
            st.image(str(DISTANCE_IMG))

    st.divider()
    st.subheader("PCA Image Comparison")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Selected Shoe**")
        show_fig(shoe_row([dict(vec=q_vec, title="Selected Shoe")], per=(3.0, 3.0)))
        st.caption("Chosen catalogue photo (64 × 64 grayscale = 4,096 pixels).")
    with c2:
        st.markdown("**Average Shoe**")
        show_fig(shoe_row([dict(vec=P["x_bar"], title="Average Shoe")], per=(3.0, 3.0)))
        st.caption("Pixel-by-pixel average of all catalogue photos.")
    with c3:
        st.markdown("**PCA Reconstruction**")
        show_fig(shoe_row([dict(vec=reconstruct(P, q_vec, K), title=f"PCA Reconstruction (K = {K})")],
                          per=(3.0, 3.0)))
        cum = float(np.cumsum(P["var_explained"])[K - 1])
        lost = 100 * float(P["lost_share"][q_row, K - 1])
        st.caption(f"K = {K} keeps {cum:.1f}% of pixel variance; this shoe loses {lost:.0f}% of its detail.")

    cum_all = float(np.cumsum(P["var_explained"])[K - 1])
    lost_cat = ", ".join(f"{c} {100 * P['lost_by_cat'][K - 1, j]:.0f}%" for j, c in enumerate(cl))
    html_block("d1-method-grid", "".join([
        f'<div><b>Selected Shoe</b><p>The chosen catalogue photo, stored as a 64 × 64 grayscale image: '
        f'4,096 numbers from 0 (black) to 255 (white). This shoe itself is excluded from the search results.</p></div>',
        f'<div><b>Average Shoe</b><p>The pixel-by-pixel average of all catalogue photos. Sharp areas are where '
        f'most shoes look alike; blurry areas are where they differ. Every shoe is described by how it differs '
        f'from this image.</p></div>',
        f'<div><b>PCA Reconstruction</b><p>The selected shoe rebuilt from only K numbers: Average + score<sub>1</sub>'
        f' × PC<sub>1</sub> + … + score<sub>K</sub> × PC<sub>K</sub>. Fine details are lost when K is small.</p>'
        f'<p><b>K = {K} keeps {cum_all:.1f}% of the pixel variation across catalogue photos. This shoe loses '
        f'{100 * detail_lost(P, q_vec, K):.0f}% of its detail (its difference from the Average Shoe). '
        f'Average loss: {lost_cat}.</b></p>'
        f'<p>Shoe Search measures distances using these same K numbers, so details missing here are also ignored by the search.</p></div>',
    ]))
    with st.expander("What do these three images show?"):
        st.markdown("**How the app sees a shoe:** Selected − Average = how this shoe differs from a typical "
                    "shoe → that difference is compressed into K numbers (PC scores) → Average + those K "
                    "numbers = Reconstruction.")
        st.markdown("1. **Selected − Average:** Subtracting the Average Shoe from the Selected Shoe leaves only "
                    "what makes this shoe different from a typical shoe, for example a higher ankle or a darker sole.\n"
                    "2. **Compressed into K numbers:** From the whole catalogue, PCA has learned the most common "
                    "patterns of difference between shoes (the principal components). Each PC score says how "
                    "strongly one of these patterns appears in this shoe, so K numbers replace 4,096 pixels.\n"
                    "3. **Average + those K numbers:** Starting from the Average Shoe and adding each pattern in "
                    "the amount given by its score rebuilds the shoe. The closer the Reconstruction looks to the "
                    "original, the better the K numbers describe the shoe.")


def render_explain(P, K, cat_id):
    cl, colors, cats = P["cat_levels"], P["cat_colors"], P["cats"]
    q_row = P["row_of"].get(int(cat_id))
    if q_row is None:
        st.error("Catalogue ID not found.")
        return
    best_k = P["best_k"]
    best_acc_vec = P["loo_by_cat"][best_k - 1]
    easiest = cl[int(np.argmax(best_acc_vec))]
    hardest = cl[int(np.argmin(best_acc_vec))]
    hard_curve = P["loo_by_cat"][:, cl.index(hardest)]
    ve = P["var_explained"]
    acc = P["methods_acc"]
    ci = cl.index(easiest)
    hi_ = cl.index(hardest)

    st.subheader("Explain PCA | What PCA learns about shoes, and where it fails")
    findings = [
        f"PCA's two biggest patterns are overall brightness (PC1, {ve[0]:.0f}% of pixel variation) and "
        f"shaft height (PC2, {ve[1]:.0f}%), not small details such as straps.",
        f"So {easiest.lower()} are easy to recognise ({100 * best_acc_vec.max():.0f}% correct) but "
        f"{hardest.lower()} are not ({100 * best_acc_vec.min():.0f}%); overall accuracy is "
        f"<b>{100 * P['loo_overall'][best_k - 1]:.0f}%</b> at the best K = {best_k}.",
        f"Adding PCs does not fix this: {hardest.lower()} accuracy peaks at {100 * hard_curve.max():.0f}% "
        f"(K = {int(np.argmax(hard_curve)) + 1}) and ends at {100 * hard_curve[-1]:.0f}% (K = {P['k_max']}).",
        f"Better ways of using the PC scores help only a little: the best idea reaches "
        f"{100 * acc[:, 0].max():.0f}% (from {100 * acc[0, 0]:.0f}%), so the limit is in the 64 × 64 grayscale images.",
    ]
    st.markdown('<p class="xp-question">Key findings</p>', unsafe_allow_html=True)
    st.markdown("<ol class='xp-findings'>" + "".join(f"<li>{f}</li>" for f in findings) + "</ol>",
                unsafe_allow_html=True)
    st.caption("Each tab below answers one question: a short answer, the graphs that support it, and what "
               "we learned. The selected shoe and the K slider in the sidebar still apply.")

    t1, t2, t3, t4 = st.tabs(["1. What does PCA look at?", "2. Which shoes can it tell apart?",
                              "3. How many PCs, and what is the limit?", "4. Can we do better?"])

    # ---- Tab 1 ----
    with t1:
        question("Question: PCA turns 4,096 pixels into a few patterns. What are those patterns?")
        answer(f"The biggest patterns are overall brightness (PC1, {ve[0]:.0f}%) and shaft height "
               f"(PC2, {ve[1]:.0f}%), not details like straps or open toes.")
        st.markdown("##### The average shoe")
        c_avg, c_txt = st.columns([4, 8])
        with c_avg:
            show_fig(shoe_row([dict(vec=P["x_bar"], title="Average shoe")], per=(2.6, 2.8)))
        with c_txt:
            reading(["<b>Sharp sole and toe:</b> almost every catalogue shoe has them in the same place.",
                     "<b>Blurry area above the ankle:</b> this is where shoes differ most, because some shoes "
                     "have a tall shaft and most do not."])
        st.markdown("##### The four biggest patterns (eigenshoes)")
        html_block("shoe-caption",
                   '<span class="legend-sw" style="background:#C64342;"></span>red and '
                   '<span class="legend-sw" style="background:#245A9C;"></span>blue areas change in opposite '
                   'directions; white areas barely matter. The % is the share of all pixel variation.')
        show_fig(shoe_row([dict(vec=P["loadings"][:, k], title=f"PC{k + 1} ({ve[k]:.1f}%)", signed=True)
                           for k in range(4)], per=(2.6, 2.9)))
        reading(["<b>PC1 (brightness):</b> one colour over the whole shoe, so the biggest difference between photos "
                 "is how dark or bright the shoe is overall.",
                 "<b>PC2 (shaft height):</b> the ankle and shaft against the toe and heel, so a tall-shafted shoe "
                 "sits at one end and a low shoe at the other.",
                 "<b>PC3, PC4:</b> smaller contrasts between parts of the shoe. Details such as straps or open toes "
                 "are too small to appear among the biggest patterns."])
        learned("PCA does not know the categories. It ranks patterns by how much they vary across photos, so its "
                "biggest patterns are brightness and shaft height. <b>Whether a pattern helps to tell categories "
                "apart is a different question:</b> tab 2 answers it.")

    # ---- Tab 2 ----
    with t2:
        question("Question: using these patterns, which categories are recognised well, and why?")
        answer(f"Only {easiest.lower()} stand apart ({100 * P['loo_by_cat'][K - 1, ci]:.0f}% correct at K = {K}), "
               f"because they are the only category marked by one big pattern: a tall shaft (PC2). "
               f"The other categories share a low silhouette and overlap.")
        st.markdown("##### Each category on the two biggest patterns (PC1 and PC2)")
        top5_rows = [int(r) for r in find_similar(P, P["X"][q_row], K, cat_id)["rows"]]
        xy = P["scores"][:, :2]
        n_rows = int(np.ceil(len(cl) / 2))
        fig = make_subplots(rows=n_rows, cols=2, shared_xaxes=True, shared_yaxes=True,
                            subplot_titles=[f"<b>{c}</b>: {100 * P['loo_by_cat'][K - 1, i]:.0f}% correct at K = {K}"
                                            for i, c in enumerate(cl)],
                            vertical_spacing=0.12, horizontal_spacing=0.06)
        for i, c in enumerate(cl):
            r_, c_ = i // 2 + 1, i % 2 + 1
            is_c = P["cats"] == c
            first = i == 0
            hover = [f"ID: {a}<br>Category: {b}" for a, b in zip(P["ids"], P["cats"])]
            fig.add_trace(go.Scatter(x=xy[~is_c, 0], y=xy[~is_c, 1], mode="markers", name="Other categories",
                                     legendgroup="other", showlegend=first,
                                     marker=dict(color="#D5DBDF", size=4),
                                     text=[h for h, m in zip(hover, is_c) if not m], hoverinfo="text"),
                          row=r_, col=c_)
            fig.add_trace(go.Scatter(x=xy[is_c, 0], y=xy[is_c, 1], mode="markers", name=c,
                                     marker=dict(color=colors[c], size=5, opacity=0.8),
                                     text=[h for h, m in zip(hover, is_c) if m], hoverinfo="text"),
                          row=r_, col=c_)
            if top5_rows:
                fig.add_trace(go.Scatter(x=xy[top5_rows, 0], y=xy[top5_rows, 1], mode="markers",
                                         name="Top 5 matches", legendgroup="top5", showlegend=first,
                                         marker=dict(color="#E74C3C", size=11, symbol="circle-open",
                                                     line=dict(width=2)),
                                         text=[f"Match #{j + 1}<br>{hover[rr]}" for j, rr in enumerate(top5_rows)],
                                         hoverinfo="text"), row=r_, col=c_)
            fig.add_trace(go.Scatter(x=[xy[q_row, 0]], y=[xy[q_row, 1]], mode="markers",
                                     name="Selected photo", legendgroup="sel", showlegend=first,
                                     marker=dict(color="black", size=12, symbol="diamond",
                                                 line=dict(color="#FFD43B", width=2)),
                                     text=[f"Selected ID: {int(cat_id)}"], hoverinfo="text"),
                          row=r_, col=c_)
        fig.update_xaxes(title_text=f"PC1: brightness ({ve[0]:.1f}%)")
        fig.update_yaxes(title_text=f"PC2: shaft height ({ve[1]:.1f}%)")
        fig.update_layout(legend=dict(orientation="h", y=-0.08))
        show_plot(fig, height=720)
        reading(["Each panel colours one category; all other shoes are grey. The panel title is that category's "
                 "accuracy at the current K.",
                 f"<b>Boots</b> sit in the upper part (high PC2 = tall shaft), mostly apart from the grey cloud.",
                 "<b>Sandals, slippers and shoes</b> all sit in the lower part and overlap each other, so PC1 and "
                 "PC2 cannot separate them.",
                 "Black diamond = the selected shoe, red circles = its Top 5 matches. Hover over a dot to see its ID."])

        st.markdown("##### How each category differs from the average shoe")
        bound = float(max(np.max(np.abs(d)) for d in P["cat_diff"]))
        show_fig(shoe_row([dict(vec=P["cat_diff"][c], title=f"{cl[c]} - average", signed=True, bound=bound,
                                title_color=colors[cl[c]],
                                bottom=f"difference size {np.sqrt(np.mean(P['cat_diff'][c] ** 2)):.1f}")
                           for c in range(len(cl))], per=(2.4, 2.8)))
        reading(["Each image = the average shoe of one category minus the average of all shoes, on the same colour "
                 "scale (red = brighter, blue = darker than average).",
                 f"<b>Boots</b> show strong colours around the ankle and shaft: one clear feature marks them out.",
                 f"{cl[P['most_alike'][0][0]]} and {cl[P['most_alike'][0][1]]} differ from the average in the most "
                 f"similar way (correlation r = {P['most_alike'][1]:.2f}; 1 = identical pattern), so their average "
                 f"shapes are hard to tell apart.",
                 f"Difference size (under each image, average pixel difference): "
                 + ", ".join(f"{c} {np.sqrt(np.mean(P['cat_diff'][i] ** 2)):.1f}" for i, c in enumerate(cl))
                 + f". {cl[int(np.argmin([np.sqrt(np.mean(d ** 2)) for d in P['cat_diff']]))]} are the closest "
                   f"to the average shoe, so they have no strong pattern of their own."])

        st.markdown("##### So which PCs do separate each category?")
        pc_names = [f"PC{p + 1}" for p in range(P["pc_t"].shape[0])]
        y_max = 1.15 * float(P["pc_t"].max())
        nrow = int(np.ceil(len(cl) / 2))
        ft = make_subplots(rows=nrow, cols=2, subplot_titles=[f"<b>{c}</b>" for c in cl],
                           vertical_spacing=0.16, horizontal_spacing=0.06)
        for j, c in enumerate(cl):
            tv = P["pc_t"][:, j]
            top2 = set(P["best_t"][:, j].tolist())
            is_top = [p in top2 for p in range(len(pc_names))]
            ft.add_trace(go.Bar(x=pc_names, y=tv, showlegend=False,
                                marker_color=["#18BC9C" if t else "#BDC3C7" for t in is_top],
                                text=[f"{v:.1f}" if t else "" for v, t in zip(tv, is_top)],
                                textposition="outside", cliponaxis=False,
                                hovertext=[f"{c} vs. all other shoes<br>{pc_names[p]}: |t| = {tv[p]:.1f}"
                                           for p in range(len(pc_names))], hoverinfo="text"),
                         row=j // 2 + 1, col=j % 2 + 1)
            ft.update_yaxes(range=[0, y_max], row=j // 2 + 1, col=j % 2 + 1)
        ft.update_layout(barmode="group")
        show_plot(ft, height=450)
        best = P["pc_t"].max(axis=0)
        top_pc = P["best_t"][0]
        strong = int(np.argmax(best))
        others = [j for j in range(len(cl)) if j != strong]
        reading(["Each panel compares one category with all other shoes on PC1–PC10. A taller bar (larger |t|) means "
                 "the category sits further from the other shoes on that PC. Green = that category's top 2 PCs "
                 "(value on top).",
                 "<b>All four panels use the same scale,</b> so the bars can be compared between categories.",
                 f"{badge(cl[strong], colors)} are set apart by one PC: PC{top_pc[strong] + 1} reaches "
                 f"|t| = {best[strong]:.1f}.",
                 "For the others even the best PC is much smaller: "
                 + ", ".join(f"{badge(cl[j], colors)} PC{top_pc[j] + 1} {best[j]:.1f}" for j in others)
                 + f" ({100 * min(best[j] for j in others) / best[strong]:.0f}% to "
                 f"{100 * max(best[j] for j in others) / best[strong]:.0f}% of the {cl[strong].lower()}' "
                 f"PC{top_pc[strong] + 1}). Every other PC is lower still.",
                 f"<b>So no single PC, or pair of PCs, separates sandals, shoes and slippers.</b> Using only each "
                 f"category's top 2 PCs reaches just {100 * acc[6, 0]:.0f}%, and giving them 3 times the weight "
                 f"adds {100 * (acc[5, 0] - acc[4, 0]):.1f} points (tab 4)."])

        st.markdown("##### Where the wrong predictions go (confusion matrix)")
        cm = confusion_matrix(P, K)
        pctm = 100 * cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        fc = go.Figure(go.Heatmap(z=pctm, x=cl, y=cl, colorscale=[[0, "#FFFFFF"], [1, "#2A9D8F"]],
                                  zmin=0, zmax=100, colorbar=dict(title="% of row")))
        ann = []
        for r_ in range(len(cl)):
            for c_ in range(len(cl)):
                ann.append(dict(x=cl[c_], y=cl[r_], showarrow=False,
                                text=f"{cm[r_, c_]}<br>({pctm[r_, c_]:.0f}%)",
                                font=dict(color="white" if pctm[r_, c_] > 55 else "#264653")))
        fc.update_layout(annotations=ann, xaxis=dict(title="Predicted category", side="top"),
                         yaxis=dict(title="Real category", autorange="reversed"))
        show_plot(fc, height=380)
        off = cm.astype(float).copy()
        np.fill_diagonal(off, 0)
        fr, to = np.argwhere(off.T == off.max())[0][::-1]  # first maximum, column by column (as R)
        items = []
        for r_ in range(len(cl)):
            row = cm[r_].astype(float)
            wrong = row.copy()
            wrong[r_] = -1
            txt = f"{100 * row[r_] / row.sum():.0f}% correct"
            if row.sum() - row[r_] > 0:
                mx = int(np.argmax(np.where(np.arange(len(cl)) == r_, -1, row)))
                txt += (f"; most mistakes are predicted as {cl[mx]} ({int(row[mx])} of "
                        f"{int(row.sum() - row[r_])} mistakes).")
            items.append(f"{badge(cl[r_], colors)} {txt}")
        extra = (" A sandal can look like a slipper with holes, but a slipper rarely looks like a sandal."
                 if cl[fr] == "Sandals" and cl[to] == "Slippers" else "")
        items.append(f"<b>Mistakes are one-sided:</b> {cm[fr, to]} {cl[fr].lower()} are predicted as "
                     f"{cl[to].lower()}, but only {cm[to, fr]} {cl[to].lower()} are predicted as "
                     f"{cl[fr].lower()}.{extra}")
        reading(["Rows = real category, columns = predicted category, using the 5 nearest neighbours at the current K "
                 "(each shoe is left out of its own search). The diagonal is correct; darker cells off the diagonal "
                 "show which categories are confused."] + items)
        learned("Classification works when a category's defining feature is also one of PCA's biggest patterns: "
                "the shaft of a boot is PC2. <b>When the difference is small and varies from shoe to shoe (sandal "
                "straps, slipper shapes),</b> the categories overlap and the 5 nearest neighbours often vote for the "
                "wrong one, mostly in one direction: a sandal looks like a slipper with holes, but a slipper rarely "
                "looks like a sandal. Their differences live in smaller PCs (for example PC3 and PC6 for shoes), "
                "which is why many PCs are needed (tab 3) and why giving those PCs more weight helps a little (tab 4).")

    # ---- Tab 3 ----
    with t3:
        question("Question: if some categories are hard, does adding more PCs help?")
        answer(f"No. Overall accuracy levels off at about {100 * P['loo_overall'][best_k - 1]:.0f}% (best K = {best_k}), "
               f"and {hardest.lower()} even get worse with more PCs: {100 * hard_curve.max():.0f}% at "
               f"K = {int(np.argmax(hard_curve)) + 1}, {100 * hard_curve[-1]:.0f}% at K = {P['k_max']}.")
        st.markdown("##### Accuracy for each category as K grows")
        ks = np.arange(1, P["k_max"] + 1)
        fa = go.Figure()
        fa.add_trace(go.Scatter(x=ks, y=100 * P["loo_overall"], mode="lines", name="Overall",
                                line=dict(color="black", width=4),
                                hovertext=[f"Overall<br>K = {k}: {100 * v:.1f}%" for k, v in zip(ks, P["loo_overall"])],
                                hoverinfo="text"))
        for j, c in enumerate(cl):
            acc_c = 100 * P["loo_by_cat"][:, j]
            fa.add_trace(go.Scatter(x=ks, y=acc_c, mode="lines", name=c,
                                    line=dict(color=colors[c], width=2, dash="dash"),
                                    hovertext=[f"{c}<br>K = {k}: {v:.1f}%" for k, v in zip(ks, acc_c)],
                                    hoverinfo="text"))
        fa.add_vline(x=K, line_dash="dot", line_color="#E76F51", annotation_text=f"Selected K={K}")
        fa.add_vline(x=best_k, line_dash="dash", line_color="grey", annotation_text=f"Best K={best_k}")
        fa.update_layout(xaxis_title="Number of PCs (K)", yaxis_title="Leave-one-out accuracy (%)",
                         yaxis_range=[0, 100], legend=dict(orientation="h", y=-0.2))
        show_plot(fa, height=420)
        items = [f"{badge(c, colors)} best {100 * P['loo_by_cat'][:, j].max():.0f}% at K = "
                 f"{int(np.argmax(P['loo_by_cat'][:, j])) + 1}; {100 * P['loo_by_cat'][best_k - 1, j]:.0f}% at the "
                 f"best overall K = {best_k}; {100 * P['loo_by_cat'][-1, j]:.0f}% at K = {P['k_max']}."
                 for j, c in enumerate(cl)]
        reading([f"Each line is the leave-one-out accuracy for K = 1 to {P['k_max']} (computed once in advance). "
                 "Hover to see exact values; click a legend item to hide a line.",
                 f"Overall accuracy rises quickly up to about K = 10–20, then stays flat around "
                 f"{100 * P['loo_overall'][best_k - 1]:.0f}%. The best overall K ({best_k}) is a compromise "
                 f"between categories:"] + items)

        st.markdown("##### The selected shoe rebuilt from K patterns")
        cum = np.cumsum(ve)
        kk = sorted(set([1, 5, best_k, min(50, P["k_max"]), K]))
        kk = [k for k in kk if k <= P["k_max"]]
        items6 = [dict(vec=P["X"][q_row], title=f"Original\n(ID {int(cat_id)})", bottom="all 4,096 pixels")]
        for k in kk:
            lab = [x for x, ok in (("best K", k == best_k), ("selected", k == K)) if ok]
            items6.append(dict(vec=reconstruct(P, P["X"][q_row], k),
                               title=f"K = {k}" + (f"\n({', '.join(lab)})" if lab else ""),
                               bottom=f"{cum[k - 1]:.0f}% variation"))
        show_fig(shoe_row(items6, per=(2.2, 2.6)))
        reading(["Small K keeps only the silhouette; details come back as K grows. The % under each image is how "
                 "much of all pixel variation those K patterns keep.",
                 "The pictures keep improving after the best K, but accuracy (above) does not: most added details "
                 "differ between individual shoes, not between categories."])

        st.markdown("##### What PCA throws away: sandals lose the most")
        lost_vals = 100 * P["lost_by_cat"][K - 1]
        order = np.argsort(lost_vals, kind="stable")
        fl = go.Figure(go.Bar(x=[cl[i] for i in order], y=lost_vals[order],
                              marker_color=[colors[cl[i]] for i in order],
                              text=[f"{v:.0f}%" for v in lost_vals[order]], textposition="outside",
                              cliponaxis=False,
                              hovertemplate="%{x}: %{y:.1f}% of detail lost<extra></extra>"))
        fl.update_layout(title=f"Average detail lost at K = {K}", yaxis=dict(title="Detail lost (%)", range=[0, 100]),
                         xaxis_title="", showlegend=False)
        lc, rc = st.columns([5, 7])
        with lc:
            show_plot(fl, height=300)
        with rc:
            items_l = []
            for name, sid in LOST_EXAMPLES:
                if sid not in P["row_of"]:
                    continue
                row = P["row_of"][sid]
                items_l.append(dict(vec=P["X"][row], title=f"{name} {sid}\noriginal"))
                items_l.append(dict(vec=reconstruct(P, P["X"][row], K), title=f"rebuilt from K = {K}",
                                    bottom=f"{100 * P['lost_share'][row, K - 1]:.0f}% detail lost"))
            if items_l:
                show_fig(shoe_row(items_l, per=(2.0, 2.6)))
        lost_sorted = [(cl[i], lost_vals[i]) for i in order]
        reading(["Detail lost = how much of a shoe's difference from the average shoe is missing after it is rebuilt "
                 "from K PCs (0% = perfect copy). The bars follow the K slider.",
                 f"At K = {K}: " + ", ".join(f"{badge(c, colors)} {v:.0f}%" for c, v in lost_sorted)
                 + f". {lost_sorted[-1][0]} lose the most and {lost_sorted[0][0].lower()} the least.",
                 "<b>Sandal 116:</b> the open gaps between the straps are filled in, so the rebuilt sandal looks like a "
                 "closed boot. Straps and holes are small and differ from sandal to sandal, so they are the first "
                 "details PCA drops.",
                 "Shoe Search compares only these rebuilt versions, so a sandal without its holes is easily matched "
                 "with slippers or shoes."])
        learned("More detail is not more useful information. After the best K, extra PCs mostly add details that "
                "differ from shoe to shoe, so they can even hurt a hard category. Sandals suffer most: their defining "
                "feature (open straps) is exactly the kind of detail PCA drops first. <b>More PCs cannot fix this. "
                "Tab 4 tests whether a better way of using the PC scores can.</b>")

    # ---- Tab 4 ----
    with t4:
        question("Question: the PC scores stay the same. Can a better way of using them fix the hard categories?")
        best_m = int(np.argmax(acc[:, 0]))
        std_gain = 100 * (acc[4, 0] - acc[0, 0])
        answer(f"A little. Giving every PC the same weight raises accuracy by {std_gain:.1f} points, and the best idea "
               f"({METHOD_NAMES[best_m]}) reaches {100 * acc[best_m, 0]:.1f}%, up from {100 * acc[0, 0]:.1f}%. "
               f"But no idea goes above {np.ceil(100 * acc[:, 0].max()):.0f}%: the limit is in the images, not in the method.")
        st.markdown("##### The ideas we tried")
        html_block("shoe-caption", html_table(
            ["Idea", "What we changed", "Why we tried it"],
            [["<b>Change the vote</b>", "Ask 3 or 9 nearest shoes instead of 5, or let closer shoes count more.",
              "Maybe 5 votes are too few or too many, and ties (2 : 2 : 1) are decided by a fixed rule."],
             ["<b>Listen to the small PCs</b>", "Divide each PC score by that PC's standard deviation, so 1 unit means "
              "'1 standard deviation away' on every PC. Like comparing people by height in cm and weight in tonnes: "
              "without rescaling, the measure with the bigger numbers decides alone.",
              "PC1 and PC2 have the widest scores and decide most of the distance, but tab 2 shows that the other "
              "categories are separated by smaller PCs."],
             ["<b>5-check</b>", "Classify each shoe 4 times, each time assuming one category and giving its top 2 PCs "
              "(by |t|) 3 times more weight. The assumed category that gets the most votes from its own check wins.",
              "Each category has its own best PCs (tab 2), so each check looks at the shoe the way that category is "
              "best recognised."],
             ["<b>Use only each category's best PCs</b>", "One-vs-rest: each category decides 'is it me?' using only "
              "its top 2 PCs.", "If a category is defined by 2 PCs, maybe the other PCs only add noise."]]))

        st.markdown("##### How standardizing changes the distance: an example")
        sds = np.std(P["scores"][:, [0, 5]], axis=0, ddof=1)
        diff = np.array([1000.0, 500.0])
        raw = diff ** 2
        zz = (diff / sds) ** 2
        st.markdown("Distance between two shoes = square root of (PC1 difference)² + (PC2 difference)² + … . "
                    "Suppose shoes A and B differ by 1,000 on PC1 and by 500 on PC6:")
        html_block("shoe-caption", html_table(
            ["", "Score difference", "Current: difference squared", "Usual spread (SD)", "In SDs",
             "Standardized: (in SDs) squared"],
            [["PC1", f"{1000:,}", f"{raw[0]:,.0f} ({100 * raw[0] / raw.sum():.0f}% of the distance)",
              f"{round(sds[0]):,}", f"{diff[0] / sds[0]:.2f}",
              f"{zz[0]:.2f} ({100 * zz[0] / zz.sum():.0f}% of the distance)"],
             ["PC6", f"{500:,}", f"{raw[1]:,.0f} ({100 * raw[1] / raw.sum():.0f}% of the distance)",
              f"{round(sds[1]):,}", f"{diff[1] / sds[1]:.2f}",
              f"{zz[1]:.2f} ({100 * zz[1] / zz.sum():.0f}% of the distance)"]]))
        reading_std = [
            f"Current: PC1 scores are spread much wider (SD {round(sds[0]):,}) than PC6 scores "
            f"(SD {round(sds[1]):,}), so the PC1 difference takes {100 * raw[0] / raw.sum():.0f}% of the distance "
            f"and PC6 is almost ignored.",
            f"But 1,000 on PC1 is only {diff[0] / sds[0]:.1f} usual steps, while 500 on PC6 is "
            f"{diff[1] / sds[1]:.1f} usual steps: the shoes really differ more on PC6.",
            f"Standardized: each difference is first divided by that PC's SD (like standard scores in exams), so PC6 "
            f"now takes {100 * zz[1] / zz.sum():.0f}% of the distance.",
            "This matters because tab 2 shows that sandals, shoes and slippers are separated by small PCs (PC3, PC4, "
            "PC6), which the current distance hardly hears."]
        html_block("xp-reading", "<ul>" + "".join(f"<li>{x}</li>" for x in reading_std) + "</ul>")

        st.markdown("##### Where the 5-check weights come from: a t-test for each category")
        st.markdown("For every category we ran a t-test on each PC: does this category's average PC score differ from "
                    "the average of all other shoes? A bigger |t| means the PC separates that category more clearly. "
                    "The top 2 PCs of each category (the green bars in the tab 2 graph) are the ones the 5-check gives "
                    "3 times more weight:")
        wl, wr = st.columns(2)
        with wl:
            html_block("shoe-caption", html_table(
                ["Check", "PCs weighted x3", "Their |t|"],
                [[f"Assume {c}", f"PC{P['best_t'][0, j] + 1}, PC{P['best_t'][1, j] + 1}",
                  f"{P['pc_t'][P['best_t'][0, j], j]:.1f}, {P['pc_t'][P['best_t'][1, j], j]:.1f}"]
                 for j, c in enumerate(cl)]))
        with wr:
            html_block("xp-reading", '<span class="xp-label">How the t-test is used</span><ul>'
                       "<li>t = (category average − average of the rest) / standard error, using Welch's t-test "
                       "(the two groups may have different spreads).</li>"
                       "<li>In tab 2 (same scale for every category), only the boots' PC2 is really tall. The best PCs "
                       "of sandals, shoes and slippers are 2 to 3 times smaller, so even with 3 times the weight they "
                       "change the result only a little.</li>"
                       "<li>In each check, the shoe is compared again with these 2 PCs counted 3 times; the category "
                       "that most often wins its own check is the answer.</li></ul>")

        st.markdown(f"##### Leave-one-out accuracy of each idea (K = {best_k}, the best K)")
        view = st.radio("View accuracy for:", ["Overall"] + cl, horizontal=True, key="xp_method_view")
        col = 0 if view == "Overall" else 1 + cl.index(view)
        vals = 100 * acc[:, col]
        now = vals[0]
        names_ord = list(reversed(METHOD_NAMES))
        vmap = {n: vals[i] for i, n in enumerate(METHOD_NAMES)}
        colors_bar = []
        for n in names_ord:
            if n == METHOD_NAMES[0]:
                colors_bar.append("#264653")
            elif vmap[n] > now + 0.5:
                colors_bar.append("#2A9D8F")
            elif vmap[n] < now - 0.5:
                colors_bar.append("#E76F51")
            else:
                colors_bar.append("#A8B5BF")
        fm = go.Figure(go.Bar(x=[vmap[n] for n in names_ord], y=names_ord, orientation="h",
                              marker_color=colors_bar, text=[f"{vmap[n]:.1f}%" for n in names_ord],
                              textposition="outside", cliponaxis=False,
                              hovertext=[f"{n}<br>{METHOD_GROUPS[n]}<br>{view} accuracy: {vmap[n]:.1f}% "
                                         f"({vmap[n] - now:+.1f} vs. now)" for n in names_ord],
                              hoverinfo="text"))
        fm.add_vline(x=now, line_dash="dash", line_color="#264653")
        fm.update_layout(xaxis=dict(title=f"{view} accuracy (%)", range=[0, 105]), yaxis=dict(title=""),
                         margin=dict(l=10))
        show_plot(fm, height=420)
        vbest = int(np.argmax(vals))
        reading(["Each bar is one idea; the dashed line is the current method. Teal = better than now, coral = worse. "
                 "Choose a category above to see its accuracy only.",
                 f"{view}: the current method gets {now:.1f}%; the best idea is {METHOD_NAMES[vbest]} with "
                 f"{vals[vbest]:.1f}%."])
        with st.expander("Show all numbers"):
            rows = [[METHOD_GROUPS[n], n] + [f"{100 * v:.1f}%" for v in acc[i]] for i, n in enumerate(METHOD_NAMES)]
            html_block("shoe-caption", html_table(["Idea", "Method", "Overall"] + cl, rows))
            st.caption("Each shoe is classified without itself, like Step 7. The ideas were chosen and tested on "
                       "the same 2,000 shoes, so small gains (1-2 percentage points) may not hold on new photos.")
        learned("Using the scores better helps a little: giving the small PCs a voice is the only idea that clearly "
                "beats the current method. Changing the vote changes almost nothing, and using only 2 PCs per category "
                "loses too much information. <b>Every idea stops below about 80%, and sandals stay near 60%.</b> The "
                "missing information (straps, colour, material) is not in the 64 × 64 grayscale photos, so the next "
                "step is better images (higher resolution, colour) or an image model, not another way of voting.")


def confusion_matrix(P, K):
    S = P["scores"][:, :K]
    D = sq_dist(S)
    nb = np.argsort(D, axis=1, kind="stable")[:, :NEIGHBORS]
    pred = vote_codes(P["truth"][nb], P["n_cat"])
    cm = np.zeros((P["n_cat"], P["n_cat"]), dtype=int)
    for t_, p_ in zip(P["truth"], pred):
        cm[t_, p_] += 1
    return cm


def render_upload(P, K):
    colors = P["cat_colors"]
    cl = P["cat_levels"]
    u1, u2 = st.columns([5, 7])
    with u1:
        up = st.file_uploader("Choose a PNG or JPG image", type=["png", "jpg", "jpeg"])
        flip = st.checkbox("Flip left-right (if your shoe faces the other way)", value=False)
        html_block("shoe-caption", "<b>For the best result:</b> one shoe seen from the side, on a white or plain "
                                   "light background, filling most of the photo. The catalogue photos are like this, "
                                   "so other photos can match poorly.")
    if up is None:
        return
    try:
        img = Image.open(up)
        vec = image_to_vector(img, flip=flip)
    except Exception:
        st.error("Could not read this image. Please upload a PNG or JPG file.")
        return
    res = find_similar(P, vec, K)
    rows = res["rows"]
    cats = [P["cats"][r] for r in rows]
    uniq = list(dict.fromkeys(cats))
    counts = {c: cats.count(c) for c in uniq}
    with u2:
        m1, m2 = st.columns(2)
        with m1:
            st.markdown(vbox("Predicted category", badge(res["pred"], colors), bg=colors[res["pred"]],
                             fg="#FFFFFF"), unsafe_allow_html=True)
        with m2:
            st.markdown(vbox("Nearest distance", f"{res['dist'][0]:.1f}",
                             f"ID {int(P['ids'][rows[0]])} at K = {K}"), unsafe_allow_html=True)
        st.markdown("**Votes:** " + " &nbsp; ".join(f"{badge(c, colors)} {counts[c]}" for c in uniq),
                    unsafe_allow_html=True)
    p1, p2 = st.columns(2)
    with p1:
        show_fig(shoe_row([dict(vec=vec, title="What the app sees (64 × 64 grayscale)")], per=(3.0, 3.0)))
    with p2:
        show_fig(shoe_row([dict(vec=reconstruct(P, vec, K), title=f"Rebuilt from K = {K} PCs")], per=(3.0, 3.0)))
    st.subheader("Top 5 Most Similar Catalogue Shoes")
    show_fig(shoe_row([dict(vec=P["X"][rows[j]],
                            title=f"#{j + 1} ID {int(P['ids'][rows[j]])}\n{cats[j]}",
                            bottom=f"Distance = {res['dist'][j]:.2f}") for j in range(NEIGHBORS)]))
    html_block("shoe-caption", "Distance = Euclidean distance between the K PC scores of your photo and of each "
                               "catalogue shoe (smaller = more similar).")


def render_pca(P, K, cat_id):
    s_tab, e_tab, u_tab = st.tabs(["Shoe Search", "Explain PCA", "Upload"])
    with s_tab:
        render_shoe_search(P, K, cat_id)
    with e_tab:
        render_explain(P, K, cat_id)
    with u_tab:
        st.subheader("Upload your own shoe photo")
        render_upload(P, K)


# ==============================================================================
# UI: DATA 1 TAB (cache-based; scene analysis and the appendix need the R helper files)
# ==============================================================================
def render_data1(D1):
    st.markdown('<div class="d2-title">How pop-like have Korean songs become?</div>', unsafe_allow_html=True)
    st.caption("We counted the lyrics of the Melon year-end charts and the Billboard Year-End Hot 100 from "
               "2006–2025 in 18 emotions and compared them.")
    if D1 is None:
        st.warning("Data 1 cache not found. The app looked for `meta.json` in:")
        st.code("\n".join(str(d / "meta.json") for d in D1_CACHE_CANDIDATES))
        st.info(f"The app folder is `{BASE}`. Put app.py in the folder that contains `pre_final_final/`, "
                "or run `Rscript export_py_cache.R` from that folder, then start the app again.")
        return
    meta = D1["meta"]
    E = meta["EMO"]
    years = meta["years"]
    eng_ym = meta["conf"]["valid"]["eng"]["ym"]
    engemo_yr = meta["engemo"]["yr"]
    t1, t2, t3, t4 = st.tabs(["1. Direction & Topic", "2. Insights", "3. Analysis Process", "Recommendations"])

    with t1:
        st.header("1. Are K-pop and Billboard songs growing closer emotionally?")
        st.subheader("The question carried over from Project 2")
        c1, c2 = st.columns(2)
        with c1:
            st.write("In Project 2, we looked at how the share of English lyrics in songs released in Korea has grown, "
                     "and analyzed how pop-like Korean songs are becoming.")
            st.write("This project keeps the same question, but also considers the emotions the lyrics express, to "
                     "look more deeply at the relationship between English lyrics and emotion.")
            st.markdown(vbox("English share of lyrics (2006 → 2025)", f"{eng_ym[0]:.0f}% → {eng_ym[-1]:.0f}%"),
                        unsafe_allow_html=True)
            st.markdown(vbox("English share of emotion words (2006 → 2025)",
                             f"{100 * engemo_yr[0]:.0f}% → {100 * engemo_yr[-1]:.0f}%"), unsafe_allow_html=True)
        with c2:
            st.markdown("#### English in K-pop lyrics (yearly average)")
            fe = go.Figure()
            fe.add_trace(go.Scatter(x=years, y=eng_ym, mode="lines+markers", name="English share of all lyrics",
                                    line=dict(color="#e3120b")))
            fe.add_trace(go.Scatter(x=years, y=[100 * v for v in engemo_yr], mode="lines+markers",
                                    name="English share of emotion words", line=dict(color="#2e6f8e")))
            fe.update_layout(yaxis_title="%", legend=dict(orientation="h", y=-0.2))
            show_plot(fe, height=320)
            st.caption("Red: English share of all lyrics. Blue: English share of emotion words.")
        html_block("card-box", "<b>Stage 1 conclusion</b> Both English lyrics and English emotion words grew in Korean "
                               "songs. → Then did the <b>emotions</b> songs express also come to resemble pop songs?")

        st.subheader("Two analyses")
        a1, a2 = st.columns(2)
        with a1:
            html_block("card-box", "<h4>Emotion analysis</h4>We counted the emotion words in lyrics into 18 emotions "
                       "(Hu &amp; Downie classification) and built emotion shares for each song. We look at how "
                       "different the emotion mix of K-pop and pop songs is (the emotion distribution gap) and at the "
                       "role of English lyrics.<p class='shoe-caption'><i>Steps ①–③</i></p>")
        with a2:
            html_block("card-box", "<h4>Scene analysis</h4>From the Korean words in the lyrics, we found the scenes "
                       "songs depict (11 scenes, such as <i>이별의 아픔</i> and <i>자기 주장·당당함</i>) with TF-IDF + NMF. "
                       "We look at which scenes' songs grew or shrank and how that changed the emotion distribution "
                       "gap.<p class='shoe-caption'><i>Steps ④–⑥</i></p>")
        ov = meta.get("overview")
        if ov:
            n_m = meta.get("n", {}).get("M", "")
            n_b = meta.get("n", {}).get("B", "")
            st.markdown(f"The analysis covers **{n_m}** Melon K-pop songs and **{n_b}** Billboard songs. We removed "
                        "foreign pop songs that charted on Melon and songs with no emotion words at all.")
        st.subheader("Data resources: preprocessing and dictionaries by analysis")
        st.caption("Choose an analysis to see its preprocessing steps together with its data resources (the emotion "
                   "dictionary or the scene categories).")
        dv = st.radio("Data resource", ["Emotion analysis", "Scene analysis"], horizontal=True,
                      label_visibility="collapsed", key="d1_dictview")
        if dv == "Emotion analysis":
            st.markdown("**1. Preprocessing.** Simply counting emotion words causes two problems, so the same "
                        "corrections were applied to every result of the emotion analysis: chorus repetition counts "
                        "one emotion many times in a song, and songs with few emotion words are decided by one word. "
                        "The corrections are a log correction and smoothing (α = 2).")
            st.markdown("**2. Data resource: 18 emotions and the emotion dictionary.** We followed the music emotion "
                        "classification of Hu & Downie (2010). Korean and English words were collected separately for "
                        "each emotion, so Korean and English lyrics are counted in the same 18 emotions. The Korean "
                        "lyric words are shown as they are, in Korean.")
            if D1["dict"] is not None:
                st.dataframe(D1["dict"], hide_index=True, width="stretch")
        else:
            st.info("The scene analysis (scene categories, preprocessing, top words and scene cards) is built from "
                    "the R helper files in pre_final_final/R/. They are not part of this Python port yet.")

    with t2:
        st.markdown('<div class="insight-box"><div class="lab">The final insight from this analysis</div>'
                    '<div class="head">Over the past 20 years, K-pop\'s emotions have moved closer to pop songs.</div>'
                    "<b>Emotion (①–③)</b><ul><li>It is not that Korean lyrics came to resemble pop songs.</li>"
                    "<li>The share of <b>English lyrics, whose emotion mix differs from Korean lyrics</b>, grew.</li></ul>"
                    "<b>Scene (④–⑤)</b><ul><li><b>이별</b> songs, whose emotions differ most from pop, <b>shrank.</b></li>"
                    "<li>Within the same scene, <b>English grew.</b> <b>당당함</b> songs came to sing <b>신남</b>·"
                    "<b>자신감</b> in English.</li></ul></div>", unsafe_allow_html=True)
        st.subheader("Answers from the sub-topics")
        if D1["cfemo"] is not None:
            st.markdown("**Emotion analysis: which emotions moved as the English share grew (2021–2025)**")
            st.dataframe(D1["cfemo"], hide_index=True, width="stretch")
        st.markdown('<div class="card-box"><b>How pop-like have Korean songs become?</b><br>'
                    "① English lyrics grew, ② the emotion mix moved toward Billboard accordingly (Billboard stayed put), "
                    "and ③ because English lyrics differ from Korean lyrics in emotion mix, the gap with Billboard "
                    "narrowed in 10 emotions as their share grew. The Korean lyrics themselves stayed the same.<br><br>"
                    "<b>So the relationship between the two charts is closer to ‘grafting’ than to ‘convergence’.</b> "
                    "K-pop attached English lyrics carrying different emotions from its Korean lyrics, while leaving "
                    "the Korean lyrics themselves as they were. As a result, a single K-pop song now carries both "
                    "Billboard's emotions and the emotions of Korean songs.</div>", unsafe_allow_html=True)
        st.markdown('<div class="card-box"><b>Seen through scenes</b> 이별 songs, which had more 슬픔 than pop songs, '
                    "shrank (④), and within the same scene English grew; the 당당함 scene is the clearest case (⑤). "
                    "But not every emotion moved closer. 몽환 actually came to exceed pop songs, and half of that came "
                    "from 자연·풍경 songs (⑥).</div>", unsafe_allow_html=True)
        html_block("card-box", "<h4>Limitations and open questions</h4>"
                   "<b>Emotion (①–③)</b><ul><li><b>Open question</b> 희망·진심 remain lower than in Billboard even when "
                   "sung in English. This gap, which language does not explain, is a distinctive trait left in K-pop.</li></ul>"
                   "<b>Scene (④–⑥)</b><ul><li><b>It does not prove causes.</b> Contributions in the scene analysis are a "
                   "calculation that splits the narrowed gap. The decline of 이별 songs and the rise of English happened "
                   "together in the same period.</li>"
                   "<li><b>We compared the first and last periods.</b> The scene analysis compared 2006–10 with 2021–25.</li>"
                   "<li><b>Scenes were found from Korean words and named by the team.</b> Each song uses only one dominant scene.</li></ul>")
        html_block("card-box", "<h4>Applying the conclusions → Service</h4>We built recommendation features using both "
                   "analyses. ‘Each scene carries different emotions’ from the scene analysis is used in Feature 1, and "
                   "‘English and Korean lyrics differ in emotion mix’ from the emotion analysis is used in Feature 2. "
                   "Both features show the best top 5 K-pop songs.<ul><li><b>Feature 1 (Find by scene and emotion)</b>: "
                   "Choose a scene in the song and the emotion you want to feel, and it picks the 5 K-pop songs of that "
                   "scene with the strongest chosen emotion.</li><li><b>Feature 2 (Find by a pop song you like)</b>: Choose "
                   "a Billboard song, and it finds the 5 K-pop songs with the most similar emotion mix, and shows whether "
                   "that similarity comes from the English or the Korean lyrics.</li></ul>")

    with t3:
        st.caption("Steps ①–③ are the emotion analysis. Steps ④–⑥ (scene analysis) are not in this port yet.")
        st.subheader("① Korean songs' emotions are coming to resemble pop songs' emotions")
        if D1["conv_tab"] is not None:
            cv = D1["conv_tab"]
            fc = go.Figure(go.Scatter(x=cv["year"], y=cv["full"], mode="lines+markers",
                                      line=dict(color="#e3120b"), name="Distance"))
            fc.update_layout(title="Distance between K-pop average and Billboard average",
                             yaxis_title="Distance (1 - cosine similarity)")
            show_plot(fc, height=320)
        if D1["moved_tab"] is not None:
            mv = D1["moved_tab"]
            fm = go.Figure()
            fm.add_trace(go.Scatter(x=mv["year"], y=mv["K"], mode="lines+markers",
                                    name="K-pop → Billboard 20-yr avg", line=dict(color="#e3120b")))
            fm.add_trace(go.Scatter(x=mv["year"], y=mv["B"], mode="lines+markers",
                                    name="Billboard → K-pop 20-yr avg", line=dict(color="#2e6f8e")))
            fm.update_layout(title="Who moved closer? (K-pop moved; Billboard stayed put)")
            show_plot(fm, height=320)
        st.subheader("② Counterfactual: What if the English share had not grown?")
        if D1["cf"] is not None:
            cf = D1["cf"]
            fcf = go.Figure()
            fcf.add_trace(go.Bar(x=cf["period"], y=cf["actual"], name="Actual distance", marker_color="#e3120b"))
            fcf.add_trace(go.Bar(x=cf["period"], y=cf["frozen"],
                                 name=f"English fixed at {100 * meta['cf_s0']:.0f}%", marker_color="#A8B5BF"))
            fcf.update_layout(barmode="group", yaxis_title="Distance to Billboard")
            show_plot(fcf, height=360)
        st.subheader("③ Emotion profile by language part")
        if D1["engemo_prof"] is not None:
            prof = D1["engemo_prof"]
            fp = go.Figure()
            for r_lbl, disp, col_hex in [("bb", "Billboard", "#2e6f8e"), ("en", "K-pop English part", "#e3120b"),
                                         ("ko", "K-pop Korean part", "#f0b4b0")]:
                if r_lbl in prof.index:
                    fp.add_trace(go.Bar(x=E, y=100.0 * prof.loc[r_lbl, E].values, name=disp, marker_color=col_hex))
            fp.update_layout(barmode="group", yaxis_title="Share (%)")
            show_plot(fp, height=400)
        if D1["cfemo"] is not None:
            st.subheader("③-2. Which emotions moved as the English share grew (2021–2025)")
            st.dataframe(D1["cfemo"], hide_index=True, width="stretch")

    with t4:
        st.subheader("Find K-pop songs by a pop song you like (Feature 2)")
        SB, SM = D1["songs_B"], D1["songs_M"]
        QB = SB[E].values.astype(float)
        CM = SM[E].values.astype(float)
        labels = [f"{t} – {a} ({y})" for t, a, y in zip(SB["title"], SB["artist"], SB["year"])]
        sel = st.selectbox("Choose a Billboard song:", range(len(labels)), format_func=lambda i: labels[i],
                           key="d1_bsong")
        r = billboard_recs(QB, CM, sel)
        o = np.argsort(-r["p"])
        st.markdown(f"**Selected:** {labels[sel]} · Top emotion: {E[o[0]]} ({100 * r['p'][o[0]]:.0f}%)")
        rows = []
        for k, j in enumerate(r["picks"]):
            w_en = float(D1["enM"][j] @ r["p"])
            w_ko = float(D1["koM"][j] @ r["p"])
            en_c = 100 * w_en / (w_en + w_ko) if (w_en + w_ko) > 0 else 0.0
            rows.append({"Rank": k + 1, "Title": SM["title"].iloc[j], "Artist": SM["artist"].iloc[j],
                         "Year": int(SM["year"].iloc[j]), "Top Emotion": E[int(np.argmax(CM[j]))],
                         "Cosine Similarity": f"{100 * r['sim'][j]:.1f}%",
                         "Similarity from English Lyrics": f"{en_c:.0f}%"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("We keep only Melon K-pop songs with the same top emotion, then pick the 5 with the highest "
                   "cosine similarity of the 18 emotion shares.")
        if D1["sc_songs"] is not None:
            st.divider()
            st.subheader("Find K-pop songs by scene and emotion (Feature 1)")
            sc = D1["sc_songs"]
            scenes = sorted(sc["scene"].dropna().unique().tolist())
            s1, s2, s3 = st.columns(3)
            scene = s1.selectbox("① Scene in the song", scenes, key="d1_scene")
            emo = s2.selectbox("② Emotion you want to feel", E,
                               index=E.index("Sad") if "Sad" in E else 0, key="d1_emo")
            lo, hi = s3.slider("③ English share (%)", 0, 100, (0, 100), step=5, key="d1_eng")
            pool = sc[(sc["scene"] == scene) & (sc["eng_pct"] >= lo) & (sc["eng_pct"] <= hi)]
            pool = pool.sort_values(emo, ascending=False).head(5)
            st.caption("Approximation of the R helper sc_recommend(): dominant scene, English-share range, then "
                       "the highest share of the chosen emotion.")
            if pool.empty:
                st.warning("No candidate songs in this English-share range.")
            else:
                st.dataframe(pool[["title", "artist", "year", "scene", emo, "eng_pct"]],
                             hide_index=True, width="stretch")
    st.info("Appendix (scene plots, recommendation method and validation) is not in this Python port yet.")


# ==============================================================================
# UI: DATA 2 TAB (Incheon airport routes)
# ==============================================================================
def render_data2(R):
    D2 = build_d2(R)
    K2 = D2["key"]
    season = D2["season"]
    st.markdown('<div class="d2-title">Passengers drop in the quiet months. Do airlines cut flights, and if not, '
                'who fills the seats?</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="d2-subtitle"><b>How the tabs build on each other:</b> ① Some regions have clear quiet months every '
        "year → ② some airlines keep flying anyway → ③ so who sits in their seats in those months? → ④ we check whether "
        "something else could explain it → ⑤ what airlines can do.</div>", unsafe_allow_html=True)
    with st.expander("About the data"):
        st.markdown(
            "- **Source:** 인천국제공항공사_항공사별 노선별 운송실적 (Public Data Portal, 2026-07-07). We downloaded the "
            "monthly CSV files and organized the data from January 2018 to December 2025 into one table (the flight "
            "counts in tab 2 also use January–June 2026).\n"
            "- **Cleaning (prepare_data2_routes.R):** kept scheduled international passenger flights only (charter and "
            "cargo flights removed), standardized airline names that changed over time, and added arrivals and departures "
            "together. Result: data/incheon_routes_monthly.csv, one row = one airline, one destination airport, one month.\n"
            "- **Local passengers:** Incheon is where their trip starts or ends (Korean or foreign, paid + free). "
            "**Transfer passengers:** Incheon is only a stop on the way: they fly in and change to another flight. They "
            "also sit on flights leaving Korea, but they are not local passengers.\n"
            "- **Flights** are recorded only from January 2025, so tabs 2 and 3 use 2025. Passenger numbers go back to "
            "2018, so tabs 1 and 4 use several years.\n"
            "- **Years left out:** 2020–2022 (COVID) and 2023 (recovery year) in tab 1; Japan 2019 too, because of the "
            "boycott of Japanese products and travel.\n"
            "- **Per day:** tab 1 uses passengers per day, so February is not low just because it is short.\n"
            "- **Airline types:** Korean LCC (Jeju Air, Jin Air, T'way, Air Premia, ...), Korean full-service (Korean Air, "
            "Asiana), Foreign airlines (all others). Tab 2 explains why we split them this way.")

    t1, t2, t3, t4, t5 = st.tabs(["1. Demand moves with the seasons", "2. Do flights follow demand?",
                                  "3. Transfer passengers fill the gap", "4. Can we trust it?",
                                  "5. Key insights"])

    # ---- Tab 1 ----
    with t1:
        d2_question("Which months are busy and which are quiet, and do they come back every year?")
        st.markdown("##### How much busier or quieter each month is than an average month")
        avg = D2["demand_avg"]
        z = np.zeros((len(D2_REGIONS), 12))
        for i, r in enumerate(D2_REGIONS):
            sub_ = avg[avg.region == r].sort_values("month")
            z[i] = 100 * (sub_["idx"].to_numpy() - 1)
        lim = float(np.max(np.abs(z)))
        text = [[("0%" if round(v) == 0 else f"{int(round(v)):+d}%") for v in row] for row in z]
        fh = go.Figure(go.Heatmap(z=z, x=MONTHS, y=D2_REGIONS, zmin=-lim, zmax=lim,
                                  colorscale=[[0, "#457B9D"], [0.5, "#FFFFFF"], [1, "#E76F51"]],
                                  text=text, texttemplate="%{text}", colorbar=dict(title="vs average<br>month", ticksuffix="%")))
        fh.update_layout(yaxis=dict(autorange="reversed"))
        show_plot(fh, height=330)
        reading(["Each cell = passengers per day in that month compared with an average month of the year. "
                 "<b>Orange = busier</b> (e.g. +17% = 17% more passengers than usual), <b>blue = quieter</b>, white = "
                 "average. Average of the normal years 2018, 2019, 2024 and 2025.",
                 "<b>Passengers here = local passengers</b>: Incheon is where their trip starts or ends (Korean or foreign). "
                 "Not everyone on a flight leaving Incheon is local: passengers who only change planes here (transfer "
                 "passengers) are not counted in this tab; they come back in tab 3."])

        st.markdown("##### Busy and quiet months at a glance")
        rows = []
        for _, d in season.iterrows():
            rows.append([d.region,
                         "None: steady all year" if d.busy == "none" else
                         f"{d.busy} (peak {MONTHS[d.peak - 1]} {100 * d.peak_pct:+.0f}%)",
                         "None: steady all year" if d.quiet == "none" else
                         f"{d.quiet} (lowest {MONTHS[d.low - 1]} {100 * d.low_pct:+.0f}%)",
                         f"{d.ratio:.2f}×"])
        html_block("shoe-caption", html_table(["Region", "Busy months (+10% or more)",
                                               "Quiet months (−10% or less)", "Busiest ÷ quietest"], rows))
        st.caption("Busy = at least 10% more passengers per day than an average month; quiet = at least 10% fewer. "
                   "Southeast Asia is the other way round: busy in the Korean winter, quiet in May.")
        jp = season[season.region == "Japan"].iloc[0]
        ne = season[season.region == "Northeast Asia"].iloc[0]
        d2_why(f"<b>Why Japan and Northeast Asia have no busy or quiet months:</b> people fly there in similar numbers "
               f"in every season. No month is even 10% above or below the average (Japan: between "
               f"{100 * jp.low_pct:+.0f}% and {100 * jp.peak_pct:+.0f}%; Northeast Asia: between "
               f"{100 * ne.low_pct:+.0f}% and {100 * ne.peak_pct:+.0f}%), so their year cannot be split into a busy "
               f"season and a quiet season. For these routes there is no 'quiet month' problem to solve.")

        st.markdown("##### How big is the season?")
        sb = season.sort_values("ratio")
        fr = go.Figure(go.Bar(x=sb.ratio, y=sb.region, orientation="h",
                              marker_color=["#E76F51" if v >= 1.4 else "#C9D3DA" for v in sb.ratio],
                              text=[f"{v:.2f}×" for v in sb.ratio], textposition="outside", cliponaxis=False,
                              textfont=dict(size=13, color="#264653")))
        fr.update_layout(xaxis=dict(title="Busiest month ÷ quietest month (passengers per day)", range=[1, 1.55],
                                    ticksuffix="×"), bargap=0.35, showlegend=False)
        show_plot(fr, height=300)
        am = season[season.region == "Americas"].iloc[0]
        eu = season[season.region == "Europe"].iloc[0]
        reading(["Passengers per day in the <b>busiest month ÷ the quietest month</b>. 1.43× = the busiest month has "
                 "43% more passengers per day than the quietest one; 1.00× = no season.",
                 f"Europe ({eu.ratio:.2f}×) and the Americas ({am.ratio:.2f}×) have the biggest season in our data: "
                 f"their gap between the busiest and quietest month is almost three times Japan's ({jp.ratio:.2f}×)."])

        st.markdown("##### Does the season come back every year?")
        d2_why("<b>Why we check this:</b> airlines can only plan for seasons that repeat. If the quiet months come at the "
               "same time every year, an airline that keeps its full schedule in those months is making a choice, not "
               "being surprised.")
        sr = season.sort_values("ratio")
        fp = go.Figure(go.Bar(x=sr.r, y=sr.region, orientation="h",
                              marker_color=["#2A9D8F" if v >= 1.25 else "#C9D3DA" for v in sr.ratio],
                              text=[f"{v:.2f}" for v in sr.r], textposition="outside", cliponaxis=False,
                              textfont=dict(size=13, color="#264653"),
                              hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
        fp.update_layout(xaxis=dict(title="Same pattern every year? (1.0 = identical)", range=[0, 1.12]),
                         bargap=0.35, showlegend=False)
        show_plot(fp, height=300)
        big = season[season.ratio >= 1.25]
        reading(["We compared the 12-month pattern of every pair of normal years (2018, 2019, 2024, 2025). "
                 "<b>1.0 = exactly the same pattern every year</b>, 0 = no relation between years.",
                 f"Yes, where there is a season: in the {len(big)} regions with clear busy and quiet months "
                 f"({', '.join(big.region)}) the pattern is almost the same every year ({big.r.min():.2f}–"
                 f"{big.r.max():.2f}). Japan ({jp.r:.2f}) and Northeast Asia ({ne.r:.2f}) are lower because they have "
                 f"almost no season to repeat: when every month is close to average, small one-off changes decide which "
                 f"month comes out a little higher."])
        d2_why(f"<b>Why we focus on the Americas next:</b> the question 'what happens to the planes in the quiet months?' "
               f"only matters where there are clear quiet months. The Americas have a big season ({am.ratio:.2f}×) that "
               f"comes back every year ({am.r:.2f}), with January–March down to {100 * am.low_pct:+.0f}%, and Korean "
               f"full-service airlines fly {100 * D2['am_fsc_flight_share']:.0f}% of the flights there.")
        learned("<b>The Americas and Europe have the biggest season in our data (busiest month about 1.4× the quietest), "
                "and it comes back every year;</b> Japan and Northeast Asia have similar demand in every season, with no "
                "real busy or quiet month. So the question 'what happens to the planes in the quiet months?' matters most "
                "on the Americas routes, and the next tabs focus there.")

    # ---- Tab 2 ----
    with t2:
        d2_question("When passengers go up and down, do airlines add and cut flights?")
        d2_why("<b>What we can and cannot see:</b> we count <b>flights</b>, not seats. An airline could also keep its "
               "flights and switch to a smaller plane in the quiet months, and that would not show here. So 'does not "
               "follow demand' below means 'does not change the number of flights'. We also only see that passengers and "
               "flights move together (or not), not which one causes the other.")
        st.markdown("##### First: why we split airlines into three types")
        st.write("Tab 1 looked at whole regions. But airlines work in different ways, so they may react to the quiet "
                 "months differently. The clearest difference in our data is how many of their passengers only change "
                 "planes at Incheon:")
        tt = D2["transfer_type"]
        ftype = go.Figure()
        for c in D2_CARRIERS:
            dc = tt[tt.carrier == c]
            ftype.add_trace(go.Bar(x=dc.region, y=100 * dc.share, name=c, marker_color=D2_CARRIER_COLORS[c],
                                   text=[f"{v:.0f}%" for v in 100 * dc.share], textposition="outside",
                                   cliponaxis=False))
        ftype.update_layout(barmode="group", xaxis=dict(categoryorder="array", categoryarray=D2_REGIONS),
                            yaxis=dict(title="Passengers who transfer at Incheon (%)"),
                            legend=dict(orientation="h", y=-0.15))
        show_plot(ftype, height=330)
        ta = D2["transfer_all"]
        am_t = tt[tt.region == "Americas"]
        reading(["Share of passengers who change planes at Incheon, 2025 (groups with 2,000+ flights).",
                 f"All routes in 2025: {100 * ta['Korean full-service']:.0f}% of passengers transfer on Korean "
                 f"full-service airlines, {100 * ta['Foreign airlines']:.0f}% on foreign airlines and only "
                 f"{100 * ta['Korean LCC']:.0f}% on Korean LCCs. On the Americas routes: "
                 + ", ".join(f"{r.carrier} {100 * r.share:.0f}%" for r in am_t.itertuples()) + ".",
                 "So from here on we compare Korean LCCs, Korean full-service airlines and foreign airlines separately. "
                 "Keep the transfer share in mind: it becomes the key in tab 3."])

        st.markdown("##### LCCs change flights with demand; full-service flights to the Americas stay flat (2025)")
        groups = st.multiselect("Select airline groups to plot:", D2_SCATTER_GROUPS,
                                default=["Korean LCC (all regions)", "Korean full-service, Americas"],
                                key="d2_scatter_groups")
        rm = D2["rm25"]
        fs = go.Figure()
        xr = [0.4, 2.5]
        fs.add_trace(go.Scatter(x=xr, y=xr, mode="lines", name="Follows fully (1.0)",
                                line=dict(color="grey", dash="dash"), hoverinfo="skip"))
        fs.add_trace(go.Scatter(x=xr, y=[1, 1], mode="lines", name="No change (0)",
                                line=dict(color="lightgrey", dash="dot"), hoverinfo="skip"))
        for g in groups:
            df = scatter_group(rm, g)
            b, a = _slope(df)
            xs = np.exp(np.linspace(np.log(df.pax_idx.min()), np.log(df.pax_idx.max()), 30))
            col = D2_GROUP_COLORS[g]
            big_ = len(df) > 500
            fs.add_trace(go.Scatter(
                x=df.pax_idx, y=df.fl_idx, mode="markers", name=g, legendgroup=g,
                marker=dict(color=col, size=5 if big_ else 8, opacity=0.25 if big_ else 0.85),
                text=[f"{ai} → {ap}, {MONTHS[m - 1]} {yy}<br>passengers {p_:.2f}, flights {f_:.2f}"
                      for ai, ap, m, yy, p_, f_ in zip(df.airline, df.airport, df.month, df.year,
                                                       df.pax_idx, df.fl_idx)],
                hoverinfo="text"))
            fs.add_trace(go.Scatter(x=xs, y=np.exp(a) * xs ** b, mode="lines", name=f"{g}: {b:.2f}",
                                    legendgroup=g, line=dict(color=col, width=4), hoverinfo="skip"))
        ticks = [0.5, 0.75, 1, 1.5, 2]
        fs.update_xaxes(type="log", range=np.log10(xr).tolist(), tickvals=ticks,
                        ticktext=["0.5", "0.75", "1", "1.5", "2"], title="Passengers (1 = the route's average month)")
        fs.update_yaxes(type="log", range=np.log10(xr).tolist(), tickvals=ticks,
                        ticktext=["0.5", "0.75", "1", "1.5", "2"], title="Flights (1 = the route's average month)")
        fs.update_layout(legend=dict(orientation="h", y=-0.18))
        show_plot(fs, height=460)
        rl = D2["resp"].get(("Americas", "Korean full-service"), float("nan"))
        rc = D2["resp"][("All regions", "Korean LCC")]
        reading(["One dot = one route in one month of 2025. Right = more passengers than the route's average month; "
                 "up = more flights.",
                 "<b>Diagonal:</b> flights follow passengers fully (response 1.0). <b>Flat line:</b> the same flights "
                 "every month (response 0). The coloured line is fitted to the dots; its slope is the supply response.",
                 f"Korean LCCs: when passengers rise 10%, flights rise about {10 * rc:.0f}% (response {rc:.2f}), so the "
                 f"dots follow the diagonal. Korean full-service to the Americas: flights rise only about {10 * rl:.0f}% "
                 f"({rl:.2f}), so the dots lie almost flat."])

        with st.expander("Is it the airline type or the region? Same region, different airline types"):
            jp_l = D2["resp"].get(("Japan", "Korean LCC"), float("nan"))
            jp_f = D2["resp"].get(("Japan", "Korean full-service"), float("nan"))
            st.markdown(f"LCCs fly mostly short routes in Asia and full-service airlines many long routes, so we "
                        f"compare them inside the same region. The gap stays (for example Japan {jp_l:.2f} vs "
                        f"{jp_f:.2f}), so it is not only a matter of region. – = fewer than 100 route-months.")
            reg_rows = []
            for r in ["Japan", "Southeast Asia", "China", "Northeast Asia", "Europe", "Americas"]:
                reg_rows.append([r] + [(f"{D2['resp'][(r, c)]:.2f}" if (r, c) in D2["resp"] else "–")
                                       for c in D2_CARRIERS])
            html_block("shoe-caption", html_table(["Region"] + D2_CARRIERS, reg_rows))
        learned("<b>Korean LCCs change their number of flights with the seasons; Korean full-service airlines to the "
                "Americas hardly do.</b> But their local passengers still fall by about 20% in the quiet months "
                "(February 2025: −22%, flights only −8%). Same flights, fewer passengers: shouldn't each flight carry far "
                "fewer passengers in January–March? Tab 3 checks.")

    # ---- Tab 3 ----
    with t3:
        d2_question("Americas routes: same flights, fewer local passengers in the quiet months. Are the planes emptier, "
                    "and if not, who fills the seats?")
        d2_why("<b>Why the Americas and January–March:</b> tab 1 showed that the Americas have the clearest quiet season, "
               "and it is always <b>January–March</b> (13–19% fewer local passengers than an average month). So this tab "
               "looks at the Americas only and compares the three airline types there.")
        st.markdown("##### Every year, January–March on the Americas routes: how big is the drop without and with transfer passengers?")
        tot_ord = ["Korean full-service", "Foreign airlines", "Korean LCC"]
        ftot = make_subplots(rows=1, cols=3, shared_yaxes=True,
                             subplot_titles=[f"<b>{c}</b>" for c in tot_ord], horizontal_spacing=0.04)
        tot_store = {}
        for i, c in enumerate(tot_ord):
            dd = _total_year(R, "Americas", c)
            tot_store[c] = dd
            show = i == 0
            ftot.add_trace(go.Bar(x=dd.year.astype(str), y=100 * dd.q_l, name="Local passengers only",
                                  legendgroup="l", showlegend=show, marker_color="#E76F51",
                                  text=[f"{v:+.0f}%" for v in 100 * dd.q_l], textposition="outside",
                                  cliponaxis=False, textfont=dict(size=10)), row=1, col=i + 1)
            ftot.add_trace(go.Bar(x=dd.year.astype(str), y=100 * dd.q_a, name="Local + transfer passengers",
                                  legendgroup="a", showlegend=show, marker_color="#2A9D8F",
                                  text=[f"{v:+.0f}%" for v in 100 * dd.q_a], textposition="outside",
                                  cliponaxis=False, textfont=dict(size=10)), row=1, col=i + 1)
        ftot.update_yaxes(range=[-48, 3], ticksuffix="%", zeroline=True, zerolinecolor="#576574")
        ftot.update_yaxes(title_text="Jan–Mar vs average month (%)", row=1, col=1)
        ftot.update_xaxes(categoryorder="array", categoryarray=[str(y) for y in D2_SHARE_YEARS])
        ftot.update_layout(barmode="group", legend=dict(orientation="h", y=-0.22), bargap=0.25)
        ftot.add_annotation(x=2, y=-18, xref="x3", yref="y3", showarrow=False,
                            text="No Korean LCC flights<br>to the Americas yet<br>(first: Air Premia, Oct 2022)",
                            font=dict(size=11, color="#576574"))
        show_plot(ftot, height=380)
        f_ = tot_store["Korean full-service"]
        o_ = tot_store["Foreign airlines"]
        l_ = tot_store["Korean LCC"]
        reading(["Passengers per day in January–March compared with that year's average month. <b>Coral</b> = local "
                 "passengers only; <b>teal</b> = local + transfer passengers. No flight counts are needed for this, so we "
                 "can use every year we have (2018, 2019, 2023, 2024, 2025; Korean LCCs only fly to the Americas from "
                 "2023). If transfer passengers fill the gap, the teal bar is much shorter than the coral one.",
                 f"Korean full-service airlines: in all {len(f_)} years transfer passengers make the January–March drop "
                 f"much smaller (on average {100 * f_.q_l.mean():+.0f}% → {100 * f_.q_a.mean():+.0f}%). Foreign airlines: "
                 f"smaller too ({100 * o_.q_l.mean():+.0f}% → {100 * o_.q_a.mean():+.0f}%). Korean LCCs (mostly Air "
                 f"Premia): no change ({100 * l_.q_l.mean():+.0f}% → {100 * l_.q_a.mean():+.0f}%), because almost none "
                 f"of their passengers transfer.",
                 "Korean LCCs first flew to the Americas in October 2022 (Air Premia), so their panel starts in 2023. "
                 "2023 was the route's first full year and its passengers were still growing (about 11,000 local "
                 "passengers in January, 25,000 in July), so part of that year's −41% is growth, not only the season."])

        st.markdown("##### Why only the Americas? The same comparison for every region (average of 2018, 2019, 2023, 2024, 2025)")
        ta_df = D2["total_all"].sort_values("removed")
        fb = go.Figure(go.Bar(
            x=100 * np.maximum(ta_df.removed, 0), y=ta_df.label, orientation="h",
            marker_color=[D2_CARRIER_COLORS[c] for c in ta_df.carrier],
            text=[f"{100 * max(v, 0):.0f}%" for v in ta_df.removed], textposition="outside", cliponaxis=False,
            hovertext=[f"{lbl}<br>swing, local only: {100 * sl:.1f}%<br>with transfers: {100 * sa:.1f}%<br>"
                       f"removed: {100 * max(v, 0):.0f}% ({yy} years)"
                       for lbl, sl, sa, v, yy in zip(ta_df.label, ta_df.sd_l, ta_df.sd_a, ta_df.removed, ta_df.years)],
            hoverinfo="text"))
        fb.update_layout(xaxis=dict(title="Share of the month-to-month swing removed by transfer passengers (%)",
                                    range=[0, 100 * max(ta_df.removed.max(), 0.01) * 1.25]),
                         yaxis=dict(title="", categoryorder="array", categoryarray=ta_df.label.tolist(),
                                    tickfont=dict(size=11)), margin=dict(l=10), bargap=0.3, showlegend=False)
        for i, c in enumerate(D2_CARRIERS):
            fb.add_annotation(x=1, xref="paper", y=0.02 + 0.06 * i, yref="paper", xanchor="right",
                              showarrow=False, text=f"<span style='color:{D2_CARRIER_COLORS[c]}'>■</span> {c}")
        show_plot(fb, height=520)
        g_ = D2["total_all"].set_index(["region", "carrier"])["removed"]
        am_fsc = g_.get(("Americas", "Korean full-service"), np.nan)
        am_for = g_.get(("Americas", "Foreign airlines"), np.nan)
        am_lcc = g_.get(("Americas", "Korean LCC"), np.nan)
        rest = D2["total_all"][D2["total_all"].region != "Americas"]
        best_rest = rest.loc[rest.removed.idxmax()]
        reading(["For each region and airline type: how much smaller the month-to-month swing in passengers per day "
                 "becomes when transfer passengers are added (5-year average, no flight counts needed). 40% = transfers "
                 "remove 40% of the swing; 0% = no help. Groups with fewer than 3 years or 300,000 passengers a year are "
                 "left out.",
                 f"Only the Americas have a real buffer: transfer passengers remove {100 * am_fsc:.0f}% of the swing for "
                 f"Korean full-service airlines and {100 * am_for:.0f}% for foreign airlines. Everywhere else it is at "
                 f"most {100 * best_rest.removed:.0f}% ({best_rest.label}), because far fewer passengers transfer there "
                 f"(tab 2). Korean LCCs to the Americas: {100 * max(0, am_lcc):.0f}%."])
        learned("<div style='font-size:1.2rem;font-weight:800;margin-bottom:6px;'>Korean full-service airlines to the "
                "Americas can keep the same flights all year because of the transfer buffer.</div>"
                "In the quiet months they lose local passengers, but transfer passengers rise at the same time. In every "
                "year from 2018 to 2025, adding transfer passengers made the January–March drop much smaller (on average "
                "−16% → −7%). Outside the Americas this buffer is small. Korean LCCs flying long-haul (mostly Air Premia) "
                "have few transfer passengers and no such buffer.")

    # ---- Tab 4 ----
    with t4:
        d2_question("Could something else explain the results?")
        st.markdown("##### Check (tab 2): the supply response computed three ways (2025)")
        ch = D2["checks"]
        short = ["Main result<br>(route by route)", "Without holiday<br>months", "All routes<br>added up"]
        fck = go.Figure()
        for g in D2_SCATTER_GROUPS:
            dg = ch[ch.group == g].set_index("check").reindex(
                ["Main result (route by route)", "Without holiday months", "All routes added up"])
            fck.add_trace(go.Scatter(
                x=short, y=dg.slope.values, mode="lines+markers+text", name=g,
                line=dict(color=D2_GROUP_COLORS[g], width=3, dash="dash" if g == "Korean full-service, Americas" else "solid"),
                marker=dict(color=D2_GROUP_COLORS[g], size=11), text=[f"{v:.2f}" for v in dg.slope.values],
                textposition="top center" if g in ("Korean LCC (all regions)", "Foreign airlines (all regions)")
                else "bottom center", textfont=dict(color=D2_GROUP_COLORS[g])))
        fck.update_layout(yaxis=dict(title="Supply response", range=[0, 1.15]), xaxis_title="",
                          legend=dict(orientation="h", y=-0.2))
        show_plot(fck, height=380)
        v_lcc = ch[(ch.group == "Korean LCC (all regions)") & (ch.check == "All routes added up")].slope.iloc[0]
        v_fsc = ch[(ch.group == "Korean full-service, Americas") & (ch.check == "All routes added up")].slope.iloc[0]
        reading(["One line per group; each dot is the supply response computed in a different way. Lines that keep "
                 "their order = the result does not depend on the method.",
                 "<b>Without holidays:</b> Lunar New Year (Jan/Feb) and Chuseok 2025 (Oct) left out. <b>All routes added "
                 "up:</b> months in which a route paused (0 flights) also count.",
                 f"Korean LCCs stay on top and full-service flights to the Americas at the bottom in all three ways. "
                 f"Adding up all routes even widens the gap (LCC {v_lcc:.2f}, full-service to the Americas {v_fsc:.2f}), "
                 f"because LCCs also pause whole routes in quiet months."])
        st.markdown("##### What we could not fix")
        lcc_am = D2["rm25"][(D2["rm25"].region == "Americas") & (D2["rm25"].carrier == "Korean LCC")]
        yp = float((lcc_am["airline_code"] == "YP").mean()) if "airline_code" in lcc_am else float("nan")
        st.markdown(
            "- We count flights, not seats: airlines could adjust with smaller planes, which we cannot see.\n"
            "- Flights are recorded only from January 2025, so the supply results in tab 2 rest on one year (2025).\n"
            f"- Korean LCCs to the Americas are mostly one airline (Air Premia, {100 * yp:.0f}% of route-months), so "
            "'LCCs have no buffer' rests on very few routes.\n"
            "- We do not know where transfer passengers come from, so we cannot say why their demand peaks in the quiet months.\n"
            "- The data has no nationality, so we only speak of local passengers (start or end their trip at Incheon), "
            "not of who they are.\n"
            "- These are patterns, not proof of cause: transfer demand may also have its own seasons.")

    # ---- Tab 5 ----
    with t5:
        d2_question("So what? What should airlines do with this?")
        st.markdown(
            f'<div class="d2-insight-headline">Korean full-service airlines keep almost the same number of flights to '
            f"the Americas all year, and their total passengers drop much less than local passengers in "
            f"January–March, every year from 2018 to 2025: transfer passengers rise when local passengers fall. "
            f"Long-haul LCCs have no such buffer.</div>", unsafe_allow_html=True)
        b1, b2, b3 = st.columns(3)
        with b1:
            st.markdown(vbox("Flights barely follow demand", f"+{10 * K2['resp_fsc_am']:.0f}%",
                             f"more flights when passengers rise 10%, Korean full-service to the Americas "
                             f"(Korean LCCs: +{10 * K2['resp_lcc']:.0f}%)"), unsafe_allow_html=True)
        with b2:
            st.markdown(vbox("Transfers shrink the swings",
                             f"{100 * K2['tot_sd_l']:.0f}% → {100 * K2['tot_sd_a']:.0f}%",
                             f"month-to-month swing in passengers, without → with transfer passengers (Korean "
                             f"full-service, Americas, {K2['tot_years']}-year average)"), unsafe_allow_html=True)
        with b3:
            st.markdown(vbox("Quiet months run on transfers",
                             f"{pct(K2['off_mean'])} vs {pct(K2['peak_mean'])}",
                             "transfer share: January–March vs September–October (5-year averages)"),
                        unsafe_allow_html=True)
        st.markdown("##### How we got here")
        st.markdown(
            "1. Tab 1: the Americas have a big season that comes back every year, so airlines know their quiet months.\n"
            "2. Tab 2: Korean LCCs cut flights in the quiet months; Korean full-service airlines to the Americas keep "
            "almost the same schedule.\n"
            "3. Tab 3: they can do this because of the transfer buffer: in every year from 2018 to 2025, when local "
            "passengers fall in January–March, transfer passengers make the drop much smaller.\n"
            "4. Tab 4: the flight result holds when measured three ways.")
        st.markdown("##### What airlines can do")
        st.markdown("<ul class='xp-findings'>"
                    "<li><b>Long-haul LCCs:</b> with no transfer passengers to fill the gap, cut flights in January–March "
                    "or find transfer partners. A new long-haul route should not start in the quiet season.</li>"
                    "<li><b>Full-service airlines:</b> sell transfer fares to fill January–March, and keep seats for local "
                    "passengers in the busy months (September–October)</li></ul>", unsafe_allow_html=True)


def scatter_group(rm, g):
    if g == "Korean full-service, Americas":
        return rm[(rm.carrier == "Korean full-service") & (rm.region == "Americas")]
    return rm[rm.carrier == D2_GROUP_CARRIER[g]]


# ==============================================================================
# UI: AI TAB (the team's texts, as in the R app)
# ==============================================================================
def ai_cell(*paras):
    return "<br><br>".join(esc(p) for p in paras)


def ai_labelled(pairs):
    return "<br><br>".join(f"<b>{esc(k)}:</b> {esc(v)}" for k, v in pairs)


def render_ai():
    st.markdown("#### Ethics Statement")
    st.info("We understand the rules on data and AI use for this project, including following the license and privacy "
            "rules of every dataset we used, understanding all of our code, and knowing that presenting AI output as our "
            "own work may be academic misconduct. We certify that we have followed all of them. Any violation is our "
            "responsibility, and we agree to receive an F in this course if we have not.")
    st.markdown("**Signed: 박선우, 송현정, 한우영, 신유진, Florian Urthaler**")

    st.markdown("#### What AI Did and What We Did")
    rows = [
        ["PCA",
         ai_cell("We came up with the analysis ideas: why only boots work well, the 5-check, one-vs-rest and same-scale "
                 "t-tests. We checked the AI output, found bugs and asked for simpler explanations. We also chose what "
                 "stays in the app and explained why sandals, shoes and slippers are hard to tell apart."),
         ai_cell("We gave AI our finished R Shiny code and the same data files, and explained which parts had to stay the "
                 "same: the 64 × 64 grayscale images, the PC scores, the five-nearest-neighbour vote with its tie-break rule, "
                 "and the saved accuracy results. When the Streamlit app was ready, we ran it ourselves and tested the same "
                 "shoes as in the R Shiny app, including the tied-vote examples (IDs 26, 43, 575 and 2), to check that the "
                 "Top 5 shoes, the predictions and the leave-one-out accuracies were the same. We also compared the "
                 "eigenshoes, the category maps and the confusion matrix graph by graph. When something was different or an "
                 "error appeared, we described the problem to AI and tested the fixed version again, until both apps gave "
                 "the same results.")],
        ["Data 1",
         ai_cell("We discussed how to build on the topic from Project 2 and how to test the hypotheses we had set up. In "
                 "Project 2 we looked at how much English had increased in Korean songs. This time we broadened the question "
                 "to whether the emotions and scenes in the songs had also come to resemble pop songs. As we ran more analyses, "
                 "the question itself shifted from 'Did K-pop get closer to pop?' to 'How did it get closer?', so we tied the "
                 "emotion analysis and the scene analysis into one storyline. We then turned the key insights into a "
                 "recommendation feature that finds K-pop songs from scene and emotion keywords or from a favorite pop song. "
                 "We designed the UI to convey not only the results but also the analysis process behind them."),
         ai_cell("We gave AI the lyrics data files and our R Shiny Data 1 tab, and listed what the Streamlit version had to "
                 "include: every analysis step, graph and table, and the song recommendation features. We then ran both apps "
                 "with the same settings and checked that the numbers, graphs and recommendations were the same. We also made "
                 "sure that the explanation texts and conclusions were the ones we had written for the R Shiny app, and asked "
                 "AI to fix any differences we found.")],
        ["Data 2",
         ai_cell("We cleaned the airport data, chose the topic and changed direction when the first idea (exit rate of new "
                 "LCC routes) failed because seasonal routes had been counted as stopped. We checked every AI result, removed "
                 "unverified claims and asked for 5 years of data instead of 1–2 years. Finally, we built the story (seasons > "
                 "flights > transfer buffer > checks), chose the Americas focus and decided what stays in the app."),
         ai_cell("We gave AI the cleaned route data and our R Shiny Data 2 tab, and explained the definitions it had to keep, "
                 "such as local and transfer passengers, passengers per day and the years left out because of COVID. After the "
                 "Streamlit app was built, we went through all five tabs and compared the key numbers with the R Shiny app: the "
                 "size of the season in each region, the supply response of each airline type and the transfer buffer on the "
                 "Americas routes. We checked that the graphs show the same patterns and that the questions, explanations and "
                 "insights are the ones we wrote, and asked AI to correct anything that did not match.")],
        ["AI",
         ai_labelled([("PCA", "AI improved the UI and built the Upload tab. It turned the team's ideas into code, ran the "
                              "tests for tabs 2–4 and suggested standardising the PCs. It also wrote the example that explains it."),
                      ("Data 1", "AI helped us find external resources to support our analysis. It also showed us results from "
                                 "several approaches to the same question, which we used as a reference when setting the direction "
                                 "of our analysis. When we reviewed the analysis as a whole, AI pointed out logical gaps and errors, "
                                 "and we recalculated from the original data to correct them. For the UI, we either refined it "
                                 "directly in R Shiny or first built several layout options in HTML, compared them, and then moved "
                                 "the chosen one into R code. AI helped us in both cases."),
                      ("Data 2", "AI turned the team's analysis ideas into code and built the charts for tabs 1–5. It ran the "
                                 "calculations (supply response, transfer buffer, 5-year checks) and suggested clearer measures, "
                                 "such as passengers per day and 'busiest ÷ quietest month'. It drafted the explanations and rewrote "
                                 "them when the team found claims that were not backed by the data.")]),
         ai_cell("AI wrote the whole Python Streamlit app from our R Shiny code. It translated the PCA (NumPy), the shoe search, "
                 "the accuracy calculations and the method comparison, rebuilt the Data 1 and Data 2 analyses with pandas, redrew "
                 "all interactive graphs with Plotly, turned the R Shiny controls into Streamlit widgets, and saved the heavy "
                 "results to files so that the app loads quickly. It also fixed the errors we reported until the results matched "
                 "the R Shiny app.")],
    ]
    html_block("shoe-caption", html_table(["Tab", "R Shiny (AI vs Team)", "Streamlit (AI vs Team)"], rows))

    st.markdown("#### Reflections")
    refl = [
        ["박선우", ai_cell("AI mainly served as a tool for directly implementing my ideas into code. It also helped guide the data "
                           "analysis process by exploring different analytical approaches and presenting visualizations of the results. "
                           "However, some of the visualizations and explanations provided by AI contained errors, and the biggest issue "
                           "was that its reasoning sometimes involved significant logical leaps. Therefore, rather than directly "
                           "incorporating AI-generated results, it was essential to double-check whether the results actually supported "
                           "the interpretations and conclusions. Through this experience, I learned that AI-generated outputs should not "
                           "be trusted without critical evaluation.")],
        ["송현정", ai_cell("In Data 2, AI helped me quickly explore the data, write the preprocessing code, compute statistics and build the "
                           "graphs. But it often over-interpreted the results. It presented a small gap as a real effect, called local "
                           "passengers 'Koreans' although the data has no nationality, and counted seasonal routes as routes that had "
                           "stopped. I found these problems by checking the numbers and graphs myself, and we tested them again with "
                           "confidence intervals and several years of data.",
                           "I also learned how much explanation matters. Because I worked on the analysis from the start, its flow felt "
                           "obvious to me. But when I looked at analyses done by other team members, their flow sometimes felt awkward and "
                           "their graphs were hard to read, and I realized my own analysis could look the same to others. So I added a "
                           "question and a reason to each tab and turned the numbers into plain words. I learned that one definition can "
                           "change a conclusion, that AI results must always be checked, and that a good analysis must be easy for others "
                           "to follow.")],
        ["한우영", ai_cell("On the PCA tab, I tried to raise our accuracy, especially for sandals, the category our app recognised worst. I "
                           "tested several ideas: changing the vote, giving each category's best PCs (found with t-tests) more weight (a "
                           "'5-check'), using only those PCs, and standardising the PCs, an idea AI suggested. Only standardising clearly "
                           "helped (74.9% → 77.0%, or 77.8% with the 5-check), and sandals stayed near 60%. The reason was that sandals are "
                           "mostly mistaken for slippers: their open straps and holes live in small PCs that the distance hardly hears, and "
                           "even at the best K about half of a sandal's detail is lost. So the limit was in the 64 × 64 grayscale images, "
                           "not in the voting rule. AI was very useful for coding and testing these ideas quickly, but it sometimes "
                           "misunderstood my requests or explained things too technically, so I had to check every result. I learned to "
                           "keep asking why a result came out that way instead of just trying another method.",
                           "Data 2 was harder. Our first idea was to use the one-year exit rate of new LCC routes to find which routes help "
                           "LCCs survive. But we forgot to separate seasonal routes, which fly only in some months, from routes that really "
                           "stopped, so our conclusions were wrong and we had to find a new direction. AI also made mistakes here. It "
                           "sometimes wrote explanations it had not checked in our data, or drew conclusions from only one or two years, and "
                           "I had to stop it and ask for proof each time. We re-analysed the data and found something we could defend: "
                           "Korean full-service airlines keep almost the same flights to the Americas all year because transfer passengers "
                           "rise when local passengers fall, and this holds in every year from 2018 to 2025. Getting there after the first "
                           "idea failed was the most rewarding part of the project. The biggest lesson was that AI is fast but not reliable "
                           "on its own: every number has to be checked against the data, and we should only show an analysis when we can "
                           "say why it matters.")],
        ["신유진", ai_cell("I relied on AI a lot for the analysis in this project. It let me run calculations quickly and compare different ways "
                           "of analyzing the same question, and it pointed out logical gaps when I tried to connect the results into one "
                           "story. But the more results piled up, the harder it became to pull them together into a single insight. I had to "
                           "accept that I couldn't use everything, and that an analysis that didn't fit the flow had to go, even when it felt "
                           "like a waste. Visualization had its own problem. Results and graphs that felt connected to me, because I had done "
                           "the analysis, looked full of logical jumps to someone seeing them for the first time. What helped most was "
                           "explaining my analysis to a teammate who hadn't worked on it and listening to their feedback, and based on that I "
                           "rebuilt almost every screen. I had packed several pieces of information into one graph to cut down the number of "
                           "graphs, but was told it was hard to follow, so I split them up again. I first showed contributions as a percentage "
                           "of the narrowed gap, but people said they had to do another calculation in their heads, so I switched everything "
                           "to a single unit that makes sense at first glance. While polishing the explanations, I even found that I had "
                           "misunderstood a measure I had created myself. Through all this, I realized how easily a graph can be read "
                           "differently from what I intended and end up passing on distorted information. There were practical mistakes too: "
                           "when linking Google Drive and Colab, I kept uploading files into a subfolder of the shared folder, so Colab "
                           "couldn't find them, and I made this mistake several times.",
                           "The biggest lesson from this project is that a visualization has to make sense to someone who knows nothing about "
                           "the analysis, and that getting there takes countless rounds of revision and thought. Good analysis means linking "
                           "one question to one graph and one conclusion so that a first-time reader can follow, rather than showing as many "
                           "results as possible. The other big lesson was about how I use AI. I used to take AI output more or less at face "
                           "value, but in this project I kept reviewing its answers until I actually understood them. Along the way I got "
                           "better at checking what a result really measures before trusting it, making sure the numbers add up, and thinking "
                           "ahead about how someone else will read a graph. If I simply follow the analysis AI suggests, it ends up driving the "
                           "work, and I get plenty of results but no story. I need to set the questions and the direction myself, and use AI "
                           "as a tool to calculate and check along the way.")],
        ["Florian Urthaler", ai_cell("Compared to Project 2, I used AI to deepen our PCA analysis—exploring how individual PCs separate shoe "
                                     "categories, testing weighted distance methods, and building clearer visuals to explain how and why PCA "
                                     "works. AI also helped me port the R Shiny app to Streamlit and manage our Git repository. While it "
                                     "occasionally overcomplicated layouts or missed R-to-Python library differences, refining its output gave "
                                     "me a much clearer grasp of what separates strong, question-driven analysis from superficial results while "
                                     "keeping our team's scope focused.")],
    ]
    html_block("shoe-caption", html_table(["Member", "Reflection"], refl))

    st.markdown("#### Contributions")
    contrib = [
        ["박선우", ai_cell("I was primarily responsible for the emotion analysis section of the Data1 tab. I used external resources to extract "
                           "emotion-related keywords and created the emotion dataset through a process of refinement and adjustment. I then "
                           "analyzed this data to identify key insights related to emotions. I was also responsible for implementing the song "
                           "recommendation feature, which recommends songs when users choose a Billboard song. Additionally, I participated in "
                           "discussions about revisions to the PCA section.")],
        ["송현정", ai_cell("I restructured the PCA tab into an insight-driven flow (question > answer > graphs > what we learned) and analyzed why "
                           "only boots were classified well, using score maps, difference images, t-statistics and a confusion matrix. I compared "
                           "ways to improve classification by leave-one-out accuracy, added the photo upload tab and cached the results to speed "
                           "up the app. In Data 2, I designed the research question and the flow of tabs 1–5, wrote the preprocessing script, and "
                           "built the supply-response scatter plot (tab 2), checked the results three ways (tab 4) and wrote the key insight with "
                           "actions for airlines (tab 5). Finally, I merged the code of each tab (PCA, Data 1 and Data 2) into one app and gave all "
                           "tabs the same layout and design.")],
        ["한우영", ai_cell("Worked with 송현정 on the PCA tab: developed the analysis further, filled in parts where the explanations were missing, "
                           "changed the UI and looked for insights. In Data 2, built the story and the presentation flow with 송현정 from the data "
                           "we collected together, then found the visualisations that best explain each of our tabs and organised the content.")],
        ["신유진", ai_cell("I collected the Data 1 lyrics, extending the Melon year-end chart lyrics from 11 to 20 years through web crawling and newly "
                           "collecting 20 years of Billboard lyrics. I was responsible for the scene analysis: I found the scenes in lyrics with an "
                           "NMF topic model, designed an analysis that splits how much closer K-pop's emotions got to pop songs into four factors, "
                           "checked the results in several ways, and drew the scene-side insights. I also designed how recommendation feature 1 "
                           "picks songs, and designed and built its screen layout myself so it works like a real service. In the app, I built the "
                           "scene analysis pages and added navigation such as a subtopic menu and appendix buttons. Throughout the project, I kept "
                           "revising my analysis, explanations and graphs based on my teammates' feedback until they could be understood at a glance.")],
        ["Florian Urthaler", ai_cell("Expanded the PCA tab (category-separability visuals and classification tests), ported the R Shiny app to "
                                     "Streamlit, managed the Git repository, and helped keep the team's analytical scope aligned.")],
    ]
    html_block("shoe-caption", html_table(["Member", "Contribution"], contrib))


# ==============================================================================
# MAIN
# ==============================================================================
def main():
    st.markdown(CSS, unsafe_allow_html=True)
    st.title("🐿️ Chipmunk")

    P = None
    if CATALOGUE_CSV.exists() and (CATALOGUE_DIR).exists():
        P = load_pca()
    if P is not None:
        st.session_state.setdefault("cat_id", int(P["ids"][0]))
        st.session_state.setdefault("K", min(20, P["k_max"]))
        best_k = P["best_k"]
        with st.sidebar:
            st.header("PCA Controls")
            st.number_input(f"Catalogue ID ({P['ids'].min()}–{P['ids'].max()})",
                            min_value=int(P["ids"].min()), max_value=int(P["ids"].max()),
                            step=1, key="cat_id")
            st.slider("Number of Principal Components (K)", min_value=1, max_value=P["k_max"],
                      step=1, key="K")
            st.button(f"Use best K (K = {best_k})", type="primary", on_click=set_k, args=(best_k,))
            st.caption("Best K = the K with the highest leave-one-out accuracy (Explain PCA → tab 3).")
            st.divider()
            st.markdown("**Try a tied vote**")
            st.caption("At K = 20, these shoes get a 2 : 2 : 1 vote. Click one to load it (K is set to 20) and see "
                       "how the tie is broken under the Top 5 table.")
            cols = st.columns(4)
            for i, tid in enumerate([26, 43, 575, 2]):
                cols[i].button(f"ID {tid}", key=f"tie_{tid}", on_click=load_tie, args=(tid,))
            st.caption("ID 575 and ID 2: the nearest shoe's category loses because it has only 1 vote "
                       "(ID 2 ends up wrong).")
    else:
        st.warning("Shoe catalogue not found (data/shoes_meta.csv and data/shoes/*.png). The PCA tab is skipped.")

    tab_pca, tab_d1, tab_d2, tab_ai = st.tabs(["PCA", "Data 1", "Data 2", "AI"])
    with tab_pca:
        if P is None:
            st.info("No shoe catalogue found.")
        else:
            render_pca(P, int(st.session_state["K"]), int(st.session_state["cat_id"]))
    with tab_d1:
        render_data1(load_d1())
    with tab_d2:
        if ROUTES_FILE.exists():
            render_data2(load_routes())
        else:
            st.warning("Data 2 file not found: data/incheon_routes_monthly.csv")
    with tab_ai:
        render_ai()


if __name__ == "__main__":
    main()"""
Chipmunk - Python Streamlit port of the R Shiny app (Project 3).

Same four tabs (PCA, Data 1, Data 2, AI), same questions, same texts and the
same numbers as the R app. Run it from the project folder (the one that holds
data/ and pre_final_final/):

    streamlit run app.py

The first start computes the PCA, the leave-one-out accuracy and the method
comparison once and saves them in generated/cache/, like the R app does.
"""

import html as _html
import itertools
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from plotly.subplots import make_subplots
from scipy import stats

st.set_page_config(page_title="Chipmunk", page_icon="🐿️", layout="wide",
                   initial_sidebar_state="expanded")

# ==============================================================================
# CONSTANTS & PATHS (same names as the R app)
# ==============================================================================
IMAGE_SIDE = 64
NEIGHBORS = 5
MAX_PCS = 100
DISC_PCS = 10                                   # PCs used for the Welch t-tests

# All paths are relative to the folder that holds app.py (the R project folder),
# so the app finds its data no matter where streamlit is started from.
BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
CATALOGUE_DIR = DATA_DIR / "shoes"
CATALOGUE_CSV = DATA_DIR / "shoes_meta.csv"
CACHE_DIR = BASE / "generated" / "cache"
PCA_FILE = CACHE_DIR / "pca_cache.npz"
LOO_FILE = CACHE_DIR / "loo_accuracy.npz"
METHODS_FILE = CACHE_DIR / "methods_cache.npz"
ROUTES_FILE = DATA_DIR / "incheon_routes_monthly.csv"
D1_DIR = BASE / "pre_final_final"
D1_CACHE = D1_DIR / "cache" / "results_py"
DISTANCE_IMG = BASE / "www" / "distance.jpg"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# The R app colours categories with hcl.colors(n, palette = "Dark 3").
# For identical colours, run hcl.colors(4, "Dark 3") in R and paste the hex codes here.
CATEGORY_PALETTE = ["#E16A86", "#909800", "#00AD9A", "#9183E6", "#D87700", "#00A3D3"]

METHOD_NAMES = [
    "Current: 5 nearest shoes", "3 nearest shoes", "9 nearest shoes",
    "Closer shoes count more (9 shoes)", "Standardized PCs", "Standardized + 5-check",
    "One-vs-rest (2 PCs per category)",
]
METHOD_GROUPS = {
    "Current: 5 nearest shoes": "Current method",
    "3 nearest shoes": "Change the vote",
    "9 nearest shoes": "Change the vote",
    "Closer shoes count more (9 shoes)": "Change the vote",
    "Standardized PCs": "Listen to the small PCs",
    "Standardized + 5-check": "Listen to the small PCs",
    "One-vs-rest (2 PCs per category)": "Use only each category's best PCs",
}
LOST_EXAMPLES = [("Boots", 1142), ("Sandals", 116)]   # a typical boot, and a sandal that turns into a boot
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTH_DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]

# Explain PCA: the R "Dark" palette used on the score maps is the same as the badges
CMAP_SIGNED = LinearSegmentedColormap.from_list(
    "pca_signed", ["#245A9C", "#FFFFFF", "#C64342"], N=201)   # blue = negative, red = positive

# ==============================================================================
# STYLE (the R app's bslib theme, in CSS)
# ==============================================================================
CSS = """
<style>
.stApp { background: #F8F4EF; }
.block-container { padding-top: 1.2rem; }
.cat-badge { display:inline-block; padding:2px 10px; border-radius:999px; color:#FFFFFF;
             font-size:.85rem; font-weight:600; margin-right:4px; }
.shoe-caption { color:#576574; font-size:.93rem; }
.xp-question { color:#576574; font-size:.85rem; font-weight:700; text-transform:uppercase;
               letter-spacing:.05em; margin:4px 0 2px; }
.xp-answer { background:#F3EAE0; border-left:6px solid #8B5E3C; border-radius:10px;
             padding:14px 18px; margin:6px 0 18px; font-size:1.15rem; font-weight:650; color:#4A3222; }
.xp-reading { background:#FBF8F4; border:1px solid #E5D8CA; border-radius:10px;
              padding:12px 16px; margin:8px 0 22px; color:#4A3222; }
.xp-reading ul, .xp-learned ul, .d2-why ul { margin-bottom:0; padding-left:1.2rem; }
.xp-learned { background:#FAF1E4; border-left:6px solid #C9A27E; border-radius:10px;
              padding:14px 18px; margin-top:8px; font-size:1.05rem; color:#4A3222; }
.xp-label { display:block; font-size:.78rem; font-weight:700; text-transform:uppercase;
            letter-spacing:.06em; margin-bottom:6px; color:#7A5C45; }
.xp-findings { font-size:1.08rem; color:#4A3222; padding-left:1.4rem; }
.xp-findings li { margin-bottom:6px; }
.d2-question { font-size:1.3rem; font-weight:750; color:#1F2D3A; background:#FFFFFF;
               border:2px solid #1F2D3A; border-radius:12px; padding:12px 18px; margin:4px 0 18px; }
.d2-why { background:#FBF8F4; border-left:4px solid #7A5C45; border-radius:8px;
          padding:10px 14px; margin:6px 0 12px; color:#4A3222; }
.d2-title { font-size:2rem; font-weight:800; color:#4A3222; line-height:1.25; margin:4px 0 8px; }
.d2-subtitle { font-size:1.05rem; color:#576574; margin-bottom:4px; }
.d2-tab-insight { border:2px solid #C9A27E; background:#FBF6EF; border-radius:14px; padding:12px 18px; }
.d2-insight-headline { font-size:1.2rem; font-weight:650; color:#4A3222; margin:4px 0 14px; }
.vbox { background:#FFFFFF; border-radius:14px; box-shadow:0 2px 10px rgba(92,58,33,.08);
        padding:14px 16px; min-height:96px; margin-bottom:8px; }
.vbox .vt { font-size:.9rem; opacity:.9; }
.vbox .vv { font-size:1.6rem; font-weight:700; line-height:1.3; }
.vbox .vs { font-size:.85rem; opacity:.9; }
.card-box { background:#FFFFFF; border-radius:14px; box-shadow:0 2px 10px rgba(92,58,33,.08);
            padding:14px 18px; margin-bottom:12px; }
.card-box h4 { margin-top:0; }
.insight-box { background:#FBF6EF; border:2px solid #C9A27E; border-radius:14px; padding:14px 18px; margin-bottom:14px; }
.insight-box .lab { font-size:.8rem; font-weight:700; text-transform:uppercase; color:#8B5E3C; }
.insight-box .head { font-size:1.2rem; font-weight:700; color:#4A3222; margin:4px 0 8px; }
.legend-sw { display:inline-block; width:14px; height:14px; margin-right:6px;
             border:1px solid #b8c4cc; border-radius:3px; vertical-align:-2px; }
.d1-method-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:12px; margin-top:10px; }
.d1-method-grid > div { padding:12px; background:#FBF8F4; border-radius:8px; }
table.pt { border-collapse:collapse; width:100%; font-size:.93rem; margin:8px 0 14px; }
table.pt th, table.pt td { border-bottom:1px solid #E5D8CA; padding:6px 8px; text-align:left;
                           vertical-align:top; color:#2B2B2B; }
table.pt th { background:#F3EAE0; color:#4A3222; }
.f1-warn { background:#fff7e0; border:1px solid #f0c060; border-radius:10px; padding:8px 12px; margin:8px 0; }
</style>
"""

_plot_counter = 0


# ==============================================================================
# SMALL HTML HELPERS
# ==============================================================================
def esc(x):
    return _html.escape(str(x))


def pct(x, digits=0):
    return f"{100 * x:.{digits}f}%"


def badge(cat, colors):
    return f'<span class="cat-badge" style="background:{colors[cat]};">{esc(cat)}</span>'


def badges(cats, colors):
    return " ".join(badge(c, colors) for c in cats)


def vbox(title, value, sub="", bg="#FFFFFF", fg="#4A3222"):
    return (f'<div class="vbox" style="background:{bg};color:{fg}">'
            f'<div class="vt">{esc(title)}</div><div class="vv">{value}</div>'
            f'<div class="vs">{sub}</div></div>')


def html_block(cls, body):
    st.markdown(f'<div class="{cls}">{body}</div>', unsafe_allow_html=True)


def question(text):
    html_block("xp-question", text)


def answer(text):
    html_block("xp-answer", text)


def reading(items):
    lis = "".join(f"<li>{i}</li>" for i in items)
    html_block("xp-reading", f'<span class="xp-label">What this graph shows</span><ul>{lis}</ul>')


def learned(body):
    html_block("xp-learned", f'<span class="xp-label">What we learned</span>{body}')


def d2_question(text):
    html_block("d2-question", f"Q. {text}")


def d2_why(body):
    html_block("d2-why", body)


def html_table(headers, rows, cls="pt"):
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def show_plot(fig, height=None):
    global _plot_counter
    _plot_counter += 1
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False},
                    key=f"plot_{_plot_counter}")


def show_fig(fig):
    st.pyplot(fig)
    plt.close(fig)


# ==============================================================================
# 1. PCA BACKEND (same steps as the R app)
# ==============================================================================
def read_png_vector(path):
    """One catalogue photo -> 4,096 grey values 0-255, column by column (as R does)."""
    img = Image.open(path)
    if img.mode in ("P", "PA"):
        img = img.convert("RGBA")
    arr = np.asarray(img, dtype=np.float64) / 255.0
    if arr.ndim == 3:
        arr = (0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
               if arr.shape[2] >= 3 else arr[:, :, 0])
    return np.round(np.clip(arr, 0, 1) * 255).flatten(order="F")


def image_to_vector(img, flip=False):
    """Uploaded PNG/JPG -> the same 4,096 numbers: grey, white background, square, 64 x 64."""
    if img.mode in ("P", "PA"):
        img = img.convert("RGBA")
    arr = np.asarray(img, dtype=np.float64) / 255.0
    if arr.ndim == 2:
        arr = arr[:, :, None]
    ch = arr.shape[2]
    gray = (0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
            if ch >= 3 else arr[:, :, 0])
    if ch in (2, 4):                                # transparent parts become white
        alpha = arr[:, :, ch - 1]
        gray = gray * alpha + (1 - alpha)
    h, w = gray.shape
    side = max(h, w)
    sq = np.ones((side, side))
    r0, c0 = (side - h) // 2, (side - w) // 2      # pad to a square with white
    sq[r0:r0 + h, c0:c0 + w] = gray
    if side >= IMAGE_SIDE:                          # shrink by averaging blocks of pixels
        grp = np.ceil(np.arange(1, side + 1) * IMAGE_SIDE / side).astype(int) - 1
        temp = np.stack([sq[grp == i].mean(axis=0) for i in range(IMAGE_SIDE)])
        small = np.stack([temp[:, grp == j].mean(axis=1) for j in range(IMAGE_SIDE)], axis=1)
    else:                                           # enlarge a tiny image
        idx = np.ceil(np.arange(1, IMAGE_SIDE + 1) * side / IMAGE_SIDE).astype(int) - 1
        small = sq[np.ix_(idx, idx)]
    if flip:
        small = small[:, ::-1]
    return np.round(np.clip(small, 0, 1) * 255).flatten(order="F")


def vote_codes(C, n_cat):
    """Majority vote per row. C = (n x k) class codes, nearest neighbour first.
    Ties go to the class whose neighbour is nearest (same rule as the R app)."""
    n = C.shape[0]
    counts = np.zeros((n, n_cat), dtype=int)
    for j in range(C.shape[1]):
        counts[np.arange(n), C[:, j]] += 1
    tied = counts == counts.max(axis=1, keepdims=True)
    in_tied = np.take_along_axis(tied, C, axis=1)
    return C[np.arange(n), np.argmax(in_tied, axis=1)]


def sq_dist(M):
    sq = (M ** 2).sum(axis=1)
    D = sq[:, None] + sq[None, :] - 2.0 * (M @ M.T)
    np.fill_diagonal(D, np.inf)                     # a shoe cannot be its own neighbour
    return D


def compute_loo(S, truth, n_cat, k_max):
    """Leave-one-out accuracy of the 5-nearest-shoes vote, for every K from 1 to K_MAX."""
    n = S.shape[0]
    D2 = np.zeros((n, n))
    overall = np.zeros(k_max)
    by_cat = np.zeros((k_max, n_cat))
    for k in range(k_max):
        D2 += (S[:, k][:, None] - S[:, k][None, :]) ** 2
        np.fill_diagonal(D2, np.inf)
        nbrs = np.argsort(D2, axis=1, kind="stable")[:, :NEIGHBORS]
        pred = vote_codes(truth[nbrs], n_cat)
        correct = pred == truth
        overall[k] = correct.mean()
        for j in range(n_cat):
            by_cat[k, j] = correct[truth == j].mean()
    return overall, by_cat


def compute_methods(scores, truth, n_cat, best_t, K):
    """Accuracy of the ideas in Explain PCA tab 4, at the best K."""
    S = scores[:, :K]
    n = S.shape[0]

    def knn(D, k=NEIGHBORS):
        return np.argsort(D, axis=1, kind="stable")[:, :k]

    def weighted_vote(D, k=9):                      # closer shoes count more
        nb = knn(D, k)
        out = np.empty(n, dtype=int)
        for i in range(n):
            w = 1.0 / np.sqrt(np.maximum(D[i, nb[i]], 1e-9))
            s = np.bincount(truth[nb[i]], weights=w, minlength=n_cat)
            out[i] = int(np.argmax(s))              # first max = alphabetical, as in R
        return out

    D_raw = sq_dist(S)
    Z = S / S.std(axis=0, ddof=1)
    preds = {}
    preds[METHOD_NAMES[0]] = vote_codes(truth[knn(D_raw, 5)], n_cat)
    preds[METHOD_NAMES[1]] = vote_codes(truth[knn(D_raw, 3)], n_cat)
    preds[METHOD_NAMES[2]] = vote_codes(truth[knn(D_raw, 9)], n_cat)
    preds[METHOD_NAMES[3]] = weighted_vote(D_raw, 9)
    preds[METHOD_NAMES[4]] = vote_codes(truth[knn(sq_dist(Z), 5)], n_cat)

    # 5-check: assume each category, give its top 2 PCs 3 times the weight
    runs_D, runs_nb = {}, {}
    for c in range(n_cat):
        w = np.ones(K)
        top = best_t[:, c]
        w[top[top < K]] = 3.0
        D = sq_dist(Z * np.sqrt(w))
        runs_D[c] = D
        runs_nb[c] = knn(D, 5)
    current = preds[METHOD_NAMES[0]]
    p5 = np.empty(n, dtype=int)
    for i in range(n):
        votes = np.array([np.sum(truth[runs_nb[c][i]] == c) for c in range(n_cat)])
        tied = np.flatnonzero(votes == votes.max())
        if len(tied) == 1:
            p5[i] = tied[0]
        elif current[i] in tied:
            p5[i] = current[i]
        else:
            mins = [runs_D[c][i, truth == c].min() for c in tied]
            p5[i] = tied[int(np.argmin(mins))]
    preds[METHOD_NAMES[5]] = p5

    # One-vs-rest: each category uses only its own top 2 PCs
    share = np.zeros((n, n_cat))
    for c in range(n_cat):
        top = best_t[:, c]
        top = top[top < K]
        nb = knn(sq_dist(Z[:, top]), 5)
        share[:, c] = np.mean(truth[nb] == c, axis=1)
    preds[METHOD_NAMES[6]] = np.argmax(share, axis=1)

    acc = np.zeros((len(METHOD_NAMES), 1 + n_cat))
    for r, name in enumerate(METHOD_NAMES):
        p = preds[name]
        acc[r, 0] = np.mean(p == truth)
        for c in range(n_cat):
            acc[r, c + 1] = np.mean(p[truth == c] == c)
    return acc


def plot_shoe(vec, title="", signed=False, bottom="", bound=None, title_color="black", ax=None):
    """Draw one 64 x 64 image the way the R app's plot_shoe() does."""
    m = np.asarray(vec, dtype=float).reshape((IMAGE_SIDE, IMAGE_SIDE), order="F")
    if signed:
        b = bound if bound is not None else float(np.max(np.abs(vec)))
        if not np.isfinite(b) or b == 0:
            b = 1.0
        cmap, lo, hi = CMAP_SIGNED, -b, b
    else:
        cmap, lo, hi = "gray", 0, 255
    ax.imshow(m, cmap=cmap, vmin=lo, vmax=hi, aspect="equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    if title:
        ax.set_title(title, fontsize=9.5, color=title_color)
    if bottom:
        ax.set_xlabel(bottom, fontsize=8.5)


def shoe_row(items, per=(2.5, 2.9)):
    """Several shoe images side by side (R's par(mfrow = c(1, n)))."""
    n = len(items)
    fig, axes = plt.subplots(1, n, figsize=(per[0] * n, per[1]), dpi=110, squeeze=False)
    for ax, it in zip(axes[0], items):
        plot_shoe(ax=ax, **it)
    fig.tight_layout(pad=0.5)
    return fig


@st.cache_resource(show_spinner="Loading shoe catalogue and computing PCA ...")
def load_pca():
    meta = pd.read_csv(CATALOGUE_CSV, encoding="utf-8-sig")
    meta.columns = [str(c).strip().lower() for c in meta.columns]
    id_col = "id" if "id" in meta.columns else meta.columns[0]
    cat_col = "category" if "category" in meta.columns else next(
        (c for c in meta.columns if "cat" in c), meta.columns[1])
    meta = meta.rename(columns={id_col: "id", cat_col: "category"})
    meta["id"] = meta["id"].astype(int)
    meta["category"] = meta["category"].astype(str).str.strip()
    ids = meta["id"].to_numpy()
    cats = meta["category"].to_numpy()
    cat_levels = sorted(meta["category"].unique().tolist())
    cat_index = {c: i for i, c in enumerate(cat_levels)}
    truth = np.array([cat_index[c] for c in cats])
    n_cat = len(cat_levels)
    cat_colors = {c: CATEGORY_PALETTE[i % len(CATEGORY_PALETTE)] for i, c in enumerate(cat_levels)}

    if PCA_FILE.exists():
        z = np.load(PCA_FILE)
        X, x_bar, loadings = z["X"], z["x_bar"], z["loadings"]
        scores, var_exp = z["scores"], z["var_explained"]
    else:
        X = np.vstack([read_png_vector(CATALOGUE_DIR / f"{i:04d}.png") for i in ids])
        x_bar = X.mean(axis=0)
        centered = X - x_bar
        n_pcs = min(MAX_PCS, X.shape[0] - 1, X.shape[1])
        _, s, vt = np.linalg.svd(centered, full_matrices=False)
        loadings = vt[:n_pcs].T
        scores = centered @ loadings
        var_exp = 100 * s[:n_pcs] ** 2 / np.sum(s ** 2)
        np.savez_compressed(PCA_FILE, X=X, x_bar=x_bar, loadings=loadings,
                            scores=scores, var_explained=var_exp)
    k_max = loadings.shape[1]

    if LOO_FILE.exists():
        z = np.load(LOO_FILE)
        loo_overall, loo_by_cat = z["overall"], z["by_cat"]
    else:
        loo_overall, loo_by_cat = compute_loo(scores, truth, n_cat, k_max)
        np.savez_compressed(LOO_FILE, overall=loo_overall, by_cat=loo_by_cat)
    best_k = int(np.argmax(loo_overall)) + 1

    # Welch |t| of every category against the rest, on PC1..PC10
    disc = min(DISC_PCS, k_max)
    pc_t = np.zeros((disc, n_cat))
    for c in range(n_cat):
        is_c = truth == c
        for p in range(disc):
            pc_t[p, c] = abs(stats.ttest_ind(scores[is_c, p], scores[~is_c, p],
                                             equal_var=False).statistic)
    best_t = np.stack([np.argsort(-pc_t[:, c], kind="stable")[:2] for c in range(n_cat)], axis=1)

    methods_acc = None
    if METHODS_FILE.exists():
        z = np.load(METHODS_FILE)
        if int(z["K"]) == best_k and list(z["names"]) == METHOD_NAMES:
            methods_acc = z["acc"]
    if methods_acc is None:
        methods_acc = compute_methods(scores, truth, n_cat, best_t, best_k)
        np.savez_compressed(METHODS_FILE, K=best_k, names=np.array(METHOD_NAMES), acc=methods_acc)

    xc_sq = ((X - x_bar) ** 2).sum(axis=1)
    cum = np.cumsum(scores ** 2, axis=1)
    lost_share = np.sqrt(np.maximum(0.0, 1 - cum / xc_sq[:, None]))
    lost_by_cat = np.stack([lost_share[truth == c].mean(axis=0) for c in range(n_cat)], axis=1)

    cat_diff = np.stack([X[truth == c].mean(axis=0) - x_bar for c in range(n_cat)])
    best_pair, best_r = (0, 1), -np.inf
    for a, b in itertools.combinations(range(n_cat), 2):
        r = np.corrcoef(cat_diff[a], cat_diff[b])[0, 1]
        if r > best_r:
            best_pair, best_r = (a, b), r

    return dict(
        ids=ids, cats=cats, cat_levels=cat_levels, truth=truth, n_cat=n_cat,
        cat_colors=cat_colors, row_of={int(i): r for r, i in enumerate(ids)},
        X=X, x_bar=x_bar, loadings=loadings, scores=scores, var_explained=var_exp,
        k_max=k_max, loo_overall=loo_overall, loo_by_cat=loo_by_cat, best_k=best_k,
        pc_t=pc_t, best_t=best_t, methods_acc=methods_acc,
        lost_share=lost_share, lost_by_cat=lost_by_cat, cat_diff=cat_diff,
        most_alike=(best_pair, float(best_r)),
    )


def find_similar(P, vec, K, exclude_id=None):
    V = P["loadings"][:, :K]
    q = (vec - P["x_bar"]) @ V
    d2 = ((P["scores"][:, :K] - q) ** 2).sum(axis=1)
    if exclude_id is not None and int(exclude_id) in P["row_of"]:
        d2[P["row_of"][int(exclude_id)]] = np.inf
    nearest = np.argsort(d2, kind="stable")[:NEIGHBORS]
    codes = P["truth"][nearest][None, :]
    pred_code = vote_codes(codes, P["n_cat"])[0]
    return dict(rows=nearest, dist=np.round(np.sqrt(d2[nearest]), 2),
                pred=P["cat_levels"][pred_code], q=q)


def reconstruct(P, vec, K):
    V = P["loadings"][:, :K]
    return P["x_bar"] + V @ ((vec - P["x_bar"]) @ V)


def detail_lost(P, vec, K):
    xc = vec - P["x_bar"]
    s = P["loadings"][:, :K].T @ xc
    return float(np.sqrt(max(0.0, 1 - np.sum(s ** 2) / np.sum(xc ** 2))))


# ==============================================================================
# 2. DATA 2 BACKEND: INCHEON AIRPORT ROUTES (same logic as the R app)
# ==============================================================================
D2_CARRIERS = ["Korean LCC", "Korean full-service", "Foreign airlines"]
D2_CARRIER_COLORS = {"Korean LCC": "#E76F51", "Korean full-service": "#264653", "Foreign airlines": "#A8B5BF"}
D2_REGIONS = ["Americas", "Europe", "China", "Japan", "Southeast Asia", "Northeast Asia"]
D2_NORMAL_YEARS = [2018, 2019, 2024, 2025]
D2_SHARE_YEARS = [2018, 2019, 2023, 2024, 2025]
D2_SCATTER_GROUPS = ["Korean LCC (all regions)", "Korean full-service (all regions)",
                     "Foreign airlines (all regions)", "Korean full-service, Americas"]
D2_GROUP_COLORS = {"Korean LCC (all regions)": "#E76F51", "Korean full-service (all regions)": "#264653",
                   "Foreign airlines (all regions)": "#A8B5BF", "Korean full-service, Americas": "#457B9D"}
D2_GROUP_CARRIER = {"Korean LCC (all regions)": "Korean LCC",
                    "Korean full-service (all regions)": "Korean full-service",
                    "Foreign airlines (all regions)": "Foreign airlines",
                    "Korean full-service, Americas": "Korean full-service"}


def days_in(y, m):
    return MONTH_DAYS[m - 1] + (1 if (m == 2 and y % 4 == 0) else 0)


def month_ranges(ms):
    """Consecutive months as ranges, e.g. 'Sep-Oct'. Wraps Dec -> Jan, as the R app does."""
    ms = sorted(set(int(m) for m in ms))
    if not ms:
        return "none"
    if len(ms) == 12:
        return "all year"
    s = set(ms)
    nxt = lambda x: x % 12 + 1
    prv = lambda x: (x - 2) % 12 + 1
    starts = [m for m in range(1, 13) if m in s and prv(m) not in s]
    parts = []
    for st_m in starts:
        en = st_m
        while nxt(en) in s and nxt(en) != st_m:
            en = nxt(en)
        parts.append(MONTHS[st_m - 1] if en == st_m else f"{MONTHS[st_m - 1]}–{MONTHS[en - 1]}")
    return ", ".join(parts)


@st.cache_data(show_spinner="Loading Data 2 (Incheon airport routes) ...")
def load_routes():
    R = pd.read_csv(ROUTES_FILE, encoding="utf-8")
    R["carrier"] = np.where(R["airline_group"].isin(D2_CARRIERS[:2]),
                            R["airline_group"], "Foreign airlines")
    return R


def _slope(df):
    b, a = np.polyfit(np.log(df["pax_idx"].to_numpy()), np.log(df["fl_idx"].to_numpy()), 1)
    return float(b), float(a)


def _monthly(R, r, c, years=(2025,)):
    s = R[(R.region == r) & (R.carrier == c) & (R.year.isin(list(years)))]
    m = s.groupby(["year", "month"], as_index=False).agg(
        passengers=("passengers", "sum"), transfer=("transfer", "sum"), flights=("flights", "sum"))
    m["share"] = m["transfer"] / (m["passengers"] + m["transfer"])
    return m


def _total_year(R, r, c):
    """Passengers per day, local only and local + transfer, per year (2018-2025)."""
    s = R[(R.region == r) & (R.carrier == c) & (R.year.isin(D2_SHARE_YEARS))]
    m = s.groupby(["year", "month"], as_index=False).agg(l=("passengers", "sum"), t=("transfer", "sum"))
    dd = np.array([days_in(y, mo) for y, mo in zip(m.year, m.month)])
    m["l"] = m["l"] / dd
    m["a"] = m["l"] + m["t"] / dd
    rows = []
    for y, g in m.groupby("year"):
        if len(g) != 12 or g["l"].sum() <= 0:
            continue
        li = g["l"] / g["l"].mean()
        ai = g["a"] / g["a"].mean()
        q = g["month"].isin([1, 2, 3]).to_numpy()
        rows.append(dict(year=int(y), sd_l=li.std(ddof=1), sd_a=ai.std(ddof=1),
                         q_l=li[q].mean() - 1, q_a=ai[q].mean() - 1))
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def build_d2(R):
    out = {}
    # Tab 1: demand by month in the normal years (per day; Japan 2019 left out)
    sub = R[R.year.isin(D2_NORMAL_YEARS) & R.region.isin(D2_REGIONS)
            & ~((R.region == "Japan") & (R.year == 2019))]
    d = sub.groupby(["region", "year", "month"], as_index=False)["passengers"].sum()
    d["p"] = d["passengers"] / np.array([days_in(y, m) for y, m in zip(d.year, d.month)])
    d["idx"] = d["p"] / d.groupby(["region", "year"])["p"].transform("mean")
    avg = d.groupby(["region", "month"], as_index=False).agg(
        idx=("idx", "mean"), lo=("idx", "min"), hi=("idx", "max"))
    season = []
    for r in D2_REGIONS:
        w = d[d.region == r].pivot(index="month", columns="year", values="idx").sort_index()
        cm = np.corrcoef(w.values.T)
        iu = np.triu_indices_from(cm, k=1)
        a = avg[avg.region == r].sort_values("month")
        iv, mv = a["idx"].to_numpy(), a["month"].to_numpy()
        season.append(dict(
            region=r, ratio=float(iv.max() / iv.min()), r=float(cm[iu].mean()),
            years=int(w.shape[1]),
            busy=month_ranges([m for m, v in zip(mv, iv) if v >= 1.10]),
            quiet=month_ranges([m for m, v in zip(mv, iv) if v <= 0.90]),
            peak=int(mv[np.argmax(iv)]), peak_pct=float(iv.max() - 1),
            low=int(mv[np.argmin(iv)]), low_pct=float(iv.min() - 1)))
    out["demand_avg"] = avg
    out["season"] = pd.DataFrame(season).sort_values("ratio", ascending=False).reset_index(drop=True)

    # Tab 2: supply response. Routes flown in at least 12 of the 18 recorded months
    cnt = (R[(R.year >= 2025) & (R.flights > 0) & (R.passengers > 0)]
           .groupby(["airline", "airport"]).size().reset_index(name="n"))
    cnt = cnt[cnt.n >= 12][["airline", "airport"]]
    rm = (R[(R.year == 2025) & (R.flights > 0) & (R.passengers > 0)]
          .merge(cnt, on=["airline", "airport"], how="inner").copy())
    g = rm.groupby(["airline", "airport"])
    rm["pax_idx"] = rm["passengers"] / g["passengers"].transform("mean")
    rm["fl_idx"] = rm["flights"] / g["flights"].transform("mean")
    out["rm25"] = rm

    resp = {}
    for c in D2_CARRIERS:
        resp[("All regions", c)] = _slope(rm[rm.carrier == c])[0]
    for r in D2_REGIONS:
        for c in D2_CARRIERS:
            s = rm[(rm.region == r) & (rm.carrier == c)]
            if len(s) >= 100:
                resp[(r, c)] = _slope(s)[0]
    out["resp"] = resp

    # Tab 3: transfer share by airline type, and the transfer buffer
    tt = (R[(R.year == 2025) & R.region.isin(D2_REGIONS)]
          .groupby(["region", "carrier"]).agg(passengers=("passengers", "sum"),
                                              transfer=("transfer", "sum"),
                                              flights=("flights", "sum")).reset_index())
    tt["share"] = tt["transfer"] / (tt["passengers"] + tt["transfer"])
    out["transfer_type"] = tt[tt.flights >= 2000].reset_index(drop=True)
    ta = R[R.year == 2025].groupby("carrier").agg(p=("passengers", "sum"), t=("transfer", "sum"))
    out["transfer_all"] = (ta["t"] / (ta["p"] + ta["t"])).to_dict()
    am = R[(R.year == 2025) & (R.region == "Americas")]
    out["am_fsc_flight_share"] = float(am.loc[am.carrier == "Korean full-service", "flights"].sum()
                                       / am["flights"].sum())

    buf = []
    for r in D2_REGIONS:
        for c in D2_CARRIERS:
            m = _monthly(R, r, c, (2025,))
            if len(m) < 12 or m["flights"].sum() < 2000:
                continue
            od = m["passengers"] / m["flights"]
            al = (m["passengers"] + m["transfer"]) / m["flights"]
            sd_od = float((od / od.mean()).std(ddof=1))
            sd_al = float((al / al.mean()).std(ddof=1))
            buf.append(dict(region=r, carrier=c, sd_od=sd_od, sd_all=sd_al,
                            corr=float(np.corrcoef(m["passengers"], m["transfer"])[0, 1]),
                            flights=int(m["flights"].sum()),
                            label=f"{r} · {c}", removed=1 - sd_al / sd_od))
    out["buffer"] = pd.DataFrame(buf)

    tot = []
    for r in D2_REGIONS:
        for c in D2_CARRIERS:
            d2y = _total_year(R, r, c)
            if d2y.empty:
                continue
            s = R[(R.region == r) & (R.carrier == c) & R.year.isin(d2y.year.tolist())]
            pax = (s["passengers"] + s["transfer"]).sum() / max(len(d2y), 1)
            if len(d2y) < 3 or pax < 300000:
                continue
            tot.append(dict(region=r, carrier=c, years=len(d2y),
                            sd_l=float(d2y.sd_l.mean()), sd_a=float(d2y.sd_a.mean()),
                            removed=1 - float(d2y.sd_a.mean()) / float(d2y.sd_l.mean()),
                            label=f"{r} · {c}"))
    out["total_all"] = pd.DataFrame(tot)
    out["total_am_fsc"] = _total_year(R, "Americas", "Korean full-service")

    # Key numbers used in the text
    s_am = _monthly(R, "Americas", "Korean full-service", tuple(D2_SHARE_YEARS))
    out["share_am_fsc"] = s_am
    out["key"] = dict(
        resp_lcc=resp[("All regions", "Korean LCC")],
        resp_fsc_am=resp.get(("Americas", "Korean full-service"), float("nan")),
        tot_sd_l=float(out["total_am_fsc"].sd_l.mean()),
        tot_sd_a=float(out["total_am_fsc"].sd_a.mean()),
        tot_years=len(out["total_am_fsc"]),
        off_mean=float(s_am.loc[s_am.month.isin([1, 2, 3]), "share"].mean()),
        peak_mean=float(s_am.loc[s_am.month.isin([9, 10]), "share"].mean()),
    )

    # Tab 4: the supply response computed three ways
    checks = []
    for gname in D2_SCATTER_GROUPS:
        sub_df = scatter_group(rm, gname)
        if gname == "Korean full-service, Americas":
            agg = _monthly(R, "Americas", "Korean full-service", (2025,))
        else:
            agg = (R[(R.year == 2025) & (R.carrier == D2_GROUP_CARRIER[gname])]
                   .groupby("month", as_index=False).agg(passengers=("passengers", "sum"),
                                                         flights=("flights", "sum")))
        agg = agg.assign(pax_idx=agg["passengers"] / agg["passengers"].mean(),
                         fl_idx=agg["flights"] / agg["flights"].mean())
        checks.append(dict(group=gname, check="Main result (route by route)", slope=_slope(sub_df)[0]))
        checks.append(dict(group=gname, check="Without holiday months",
                           slope=_slope(sub_df[~sub_df.month.isin([1, 2, 10])])[0]))
        checks.append(dict(group=gname, check="All routes added up",
                           slope=_slope(agg)[0]))
    out["checks"] = pd.DataFrame(checks)
    return out


# ==============================================================================
# 3. DATA 1 BACKEND (reads the exported cache, same keys as the current app)
# ==============================================================================
@st.cache_data(show_spinner="Loading Data 1 (K-pop & Billboard lyrics) ...")
def load_d1():
    f = D1_CACHE / "meta.json"
    if not f.exists():
        return None

    def rd(name, **kw):
        p = D1_CACHE / name
        return pd.read_csv(p, **kw) if p.exists() else None

    return {
        "meta": json.loads(f.read_text(encoding="utf-8")),
        "songs_B": rd("songs_B.csv"), "songs_M": rd("songs_M.csv"),
        "enM": rd("songs_enM.csv").values, "koM": rd("songs_koM.csv").values,
        "sc_songs": rd("sc_songs.csv"), "dict": rd("dict.csv"),
        "conv_tab": rd("conv_tab.csv"), "moved_tab": rd("moved_tab.csv"),
        "cf": rd("cf.csv"), "cfemo": rd("cfemo.csv"), "engbuck": rd("engbuck.csv"),
        "link_cov": rd("link_cov.csv"), "link_eng": rd("link_eng.csv"),
        "engemo_prof": rd("engemo_prof.csv", index_col=0),
        "bucket_prof": rd("bucket_prof.csv", index_col=0),
    }


def billboard_recs(QB, CM, idx):
    """Feature 2: the 5 K-pop songs with the most similar emotion mix (R: rec())."""
    p = QB[idx]
    t = int(np.argmax(p))
    sim = (CM @ p) / (np.linalg.norm(CM, axis=1) * np.linalg.norm(p))
    cand = np.flatnonzero(np.argmax(CM, axis=1) == t)
    picks = list(cand[np.argsort(-sim[cand], kind="stable")][:5])
    fb = [False] * len(picks)
    if len(picks) < 5:
        cs = set(cand.tolist())
        others = [i for i in np.argsort(-sim, kind="stable") if i not in cs][:5 - len(picks)]
        picks += others
        fb += [True] * len(others)
    return dict(p=p, t=t, sim=sim, cand=cand, picks=np.array(picks), fb=fb)


# ==============================================================================
# UI: PCA TAB
# ==============================================================================
def set_k(v):
    st.session_state["K"] = int(v)


def load_tie(tid):
    st.session_state["K"] = 20
    st.session_state["cat_id"] = int(tid)


def render_shoe_search(P, K, cat_id):
    cl, colors, cats = P["cat_levels"], P["cat_colors"], P["cats"]
    hit = np.flatnonzero(P["ids"] == int(cat_id))
    if len(hit) == 0:
        st.error("Catalogue ID not found.")
        return
    q_row = int(hit[0])
    q_vec = P["X"][q_row]
    actual = cats[q_row]
    res = find_similar(P, q_vec, K, exclude_id=cat_id)
    pred = res["pred"]
    correct = pred.lower() == actual.lower()
    best_id = int(P["ids"][res["rows"][0]])

    html_block("shoe-caption", f"<b>Category colors:</b> {badges(cl, colors)}")
    b = st.columns(4)
    with b[0]:
        st.markdown(vbox("Predicted category", badge(pred, colors), bg=colors[pred], fg="#FFFFFF"),
                    unsafe_allow_html=True)
    with b[1]:
        st.markdown(vbox("Actual category", badge(actual, colors), bg=colors[actual], fg="#FFFFFF"),
                    unsafe_allow_html=True)
    with b[2]:
        st.markdown(vbox("Result", "Correct" if correct else "Incorrect",
                         bg="#FFFFFF", fg="#2E9E5B" if correct else "#D64545"), unsafe_allow_html=True)
    with b[3]:
        st.markdown(vbox("Nearest distance", f"{res['dist'][0]:.1f}",
                         f"ID {best_id} at K = {K}"), unsafe_allow_html=True)

    st.divider()
    left, right = st.columns([5, 7])
    with left:
        st.subheader("Best Match")
        bm = res["rows"][0]
        show_fig(shoe_row([dict(vec=P["X"][bm], title=f"Catalogue ID {best_id}")], per=(3.2, 3.2)))
    with right:
        st.subheader("Top 5 Similar Shoes")
        rows = []
        for j in range(NEIGHBORS):
            r = res["rows"][j]
            rows.append([j + 1, int(P["ids"][r]), badge(cats[r], colors), f"{res['dist'][j]:.2f}"])
        html_block("shoe-caption", html_table(["Rank", "ID", "Category", "Distance"], rows))
        top_cats = [cats[r] for r in res["rows"]]
        uniq = list(dict.fromkeys(top_cats))
        counts = {c: top_cats.count(c) for c in uniq}
        max_n = max(counts.values())
        tied = [c for c in uniq if counts[c] == max_n]
        votes_html = " &nbsp; ".join(f"{badge(c, colors)} <b>{counts[c]}</b>" for c in uniq)
        st.markdown(f"**Votes:** {votes_html}", unsafe_allow_html=True)
        if len(tied) > 1:
            st.caption(f"Tie between {' and '.join(tied)} ({max_n} votes each). {pred} is chosen because "
                       f"its closest shoe is at rank #{top_cats.index(pred) + 1}, ahead of the other tied categories.")
        else:
            st.caption(f"{pred} has the most votes ({max_n} of {NEIGHBORS}).")

    st.subheader("Top 5 Nearest Neighbors")
    show_fig(shoe_row([dict(vec=P["X"][res["rows"][j]],
                            title=f"#{j + 1} ID {int(P['ids'][res['rows'][j]])}\n{cats[res['rows'][j]]}",
                            bottom=f"Distance = {res['dist'][j]:.2f}") for j in range(NEIGHBORS)]))
    st.caption("Distance = Euclidean distance to the selected shoe using its first K PC scores "
               "(smaller = more similar).")

    with st.expander("How are the distance and the predicted category decided?"):
        st.markdown("1. **Distance:** Every shoe is turned into K numbers (its PC scores). The distance "
                    "between the selected shoe ($q$) and a catalogue shoe ($s$) is the straight-line "
                    "(Euclidean) distance between their K scores:")
        st.latex(r"d(q, s) = \sqrt{\sum_{k=1}^{K} (q_k - s_k)^2}")
        st.markdown("A smaller distance means a more similar shoe. The selected shoe itself is left out, "
                    "so it cannot match itself. Because only the first K scores are used, the distances "
                    "and even the ranking can change when you move the K slider.")
        st.markdown("2. **Majority vote:** The 5 nearest shoes each vote for their own category, and the "
                    "category with the most votes is the prediction.")
        st.markdown("3. **Tie-break:** If two categories get the same number of votes, the one whose shoe "
                    "appears first in the ranking (i.e., the closest shoe) wins.")
        html_block("shoe-caption", html_table(
            ["Top 5 categories (rank 1 → 5)", "Votes", "Prediction"],
            [["Shoes, Shoes, Slippers, Boots, Boots", "Shoes 2 · Boots 2 · Slippers 1",
              "Shoes (tied with Boots, but Shoes is at rank 1)"],
             ["Slippers, Boots, Shoes, Shoes, Boots", "Boots 2 · Shoes 2 · Slippers 1",
              "Boots (first tied shoe is at rank 2; Slippers is closest but has only 1 vote)"]]))
        html_block("shoe-caption", "Illustrative examples. For real tied votes, click ID 26 or ID 43 "
                                   "under 'Try a tied vote' in the sidebar.")
        if DISTANCE_IMG.exists():
            st.image(str(DISTANCE_IMG))

    st.divider()
    st.subheader("PCA Image Comparison")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Selected Shoe**")
        show_fig(shoe_row([dict(vec=q_vec, title="Selected Shoe")], per=(3.0, 3.0)))
        st.caption("Chosen catalogue photo (64 × 64 grayscale = 4,096 pixels).")
    with c2:
        st.markdown("**Average Shoe**")
        show_fig(shoe_row([dict(vec=P["x_bar"], title="Average Shoe")], per=(3.0, 3.0)))
        st.caption("Pixel-by-pixel average of all catalogue photos.")
    with c3:
        st.markdown("**PCA Reconstruction**")
        show_fig(shoe_row([dict(vec=reconstruct(P, q_vec, K), title=f"PCA Reconstruction (K = {K})")],
                          per=(3.0, 3.0)))
        cum = float(np.cumsum(P["var_explained"])[K - 1])
        lost = 100 * float(P["lost_share"][q_row, K - 1])
        st.caption(f"K = {K} keeps {cum:.1f}% of pixel variance; this shoe loses {lost:.0f}% of its detail.")

    cum_all = float(np.cumsum(P["var_explained"])[K - 1])
    lost_cat = ", ".join(f"{c} {100 * P['lost_by_cat'][K - 1, j]:.0f}%" for j, c in enumerate(cl))
    html_block("d1-method-grid", "".join([
        f'<div><b>Selected Shoe</b><p>The chosen catalogue photo, stored as a 64 × 64 grayscale image: '
        f'4,096 numbers from 0 (black) to 255 (white). This shoe itself is excluded from the search results.</p></div>',
        f'<div><b>Average Shoe</b><p>The pixel-by-pixel average of all catalogue photos. Sharp areas are where '
        f'most shoes look alike; blurry areas are where they differ. Every shoe is described by how it differs '
        f'from this image.</p></div>',
        f'<div><b>PCA Reconstruction</b><p>The selected shoe rebuilt from only K numbers: Average + score<sub>1</sub>'
        f' × PC<sub>1</sub> + … + score<sub>K</sub> × PC<sub>K</sub>. Fine details are lost when K is small.</p>'
        f'<p><b>K = {K} keeps {cum_all:.1f}% of the pixel variation across catalogue photos. This shoe loses '
        f'{100 * detail_lost(P, q_vec, K):.0f}% of its detail (its difference from the Average Shoe). '
        f'Average loss: {lost_cat}.</b></p>'
        f'<p>Shoe Search measures distances using these same K numbers, so details missing here are also ignored by the search.</p></div>',
    ]))
    with st.expander("What do these three images show?"):
        st.markdown("**How the app sees a shoe:** Selected − Average = how this shoe differs from a typical "
                    "shoe → that difference is compressed into K numbers (PC scores) → Average + those K "
                    "numbers = Reconstruction.")
        st.markdown("1. **Selected − Average:** Subtracting the Average Shoe from the Selected Shoe leaves only "
                    "what makes this shoe different from a typical shoe, for example a higher ankle or a darker sole.\n"
                    "2. **Compressed into K numbers:** From the whole catalogue, PCA has learned the most common "
                    "patterns of difference between shoes (the principal components). Each PC score says how "
                    "strongly one of these patterns appears in this shoe, so K numbers replace 4,096 pixels.\n"
                    "3. **Average + those K numbers:** Starting from the Average Shoe and adding each pattern in "
                    "the amount given by its score rebuilds the shoe. The closer the Reconstruction looks to the "
                    "original, the better the K numbers describe the shoe.")


def render_explain(P, K, cat_id):
    cl, colors, cats = P["cat_levels"], P["cat_colors"], P["cats"]
    q_row = P["row_of"].get(int(cat_id))
    if q_row is None:
        st.error("Catalogue ID not found.")
        return
    best_k = P["best_k"]
    best_acc_vec = P["loo_by_cat"][best_k - 1]
    easiest = cl[int(np.argmax(best_acc_vec))]
    hardest = cl[int(np.argmin(best_acc_vec))]
    hard_curve = P["loo_by_cat"][:, cl.index(hardest)]
    ve = P["var_explained"]
    acc = P["methods_acc"]
    ci = cl.index(easiest)
    hi_ = cl.index(hardest)

    st.subheader("Explain PCA | What PCA learns about shoes, and where it fails")
    findings = [
        f"PCA's two biggest patterns are overall brightness (PC1, {ve[0]:.0f}% of pixel variation) and "
        f"shaft height (PC2, {ve[1]:.0f}%), not small details such as straps.",
        f"So {easiest.lower()} are easy to recognise ({100 * best_acc_vec.max():.0f}% correct) but "
        f"{hardest.lower()} are not ({100 * best_acc_vec.min():.0f}%); overall accuracy is "
        f"<b>{100 * P['loo_overall'][best_k - 1]:.0f}%</b> at the best K = {best_k}.",
        f"Adding PCs does not fix this: {hardest.lower()} accuracy peaks at {100 * hard_curve.max():.0f}% "
        f"(K = {int(np.argmax(hard_curve)) + 1}) and ends at {100 * hard_curve[-1]:.0f}% (K = {P['k_max']}).",
        f"Better ways of using the PC scores help only a little: the best idea reaches "
        f"{100 * acc[:, 0].max():.0f}% (from {100 * acc[0, 0]:.0f}%), so the limit is in the 64 × 64 grayscale images.",
    ]
    st.markdown('<p class="xp-question">Key findings</p>', unsafe_allow_html=True)
    st.markdown("<ol class='xp-findings'>" + "".join(f"<li>{f}</li>" for f in findings) + "</ol>",
                unsafe_allow_html=True)
    st.caption("Each tab below answers one question: a short answer, the graphs that support it, and what "
               "we learned. The selected shoe and the K slider in the sidebar still apply.")

    t1, t2, t3, t4 = st.tabs(["1. What does PCA look at?", "2. Which shoes can it tell apart?",
                              "3. How many PCs, and what is the limit?", "4. Can we do better?"])

    # ---- Tab 1 ----
    with t1:
        question("Question: PCA turns 4,096 pixels into a few patterns. What are those patterns?")
        answer(f"The biggest patterns are overall brightness (PC1, {ve[0]:.0f}%) and shaft height "
               f"(PC2, {ve[1]:.0f}%), not details like straps or open toes.")
        st.markdown("##### The average shoe")
        c_avg, c_txt = st.columns([4, 8])
        with c_avg:
            show_fig(shoe_row([dict(vec=P["x_bar"], title="Average shoe")], per=(2.6, 2.8)))
        with c_txt:
            reading(["<b>Sharp sole and toe:</b> almost every catalogue shoe has them in the same place.",
                     "<b>Blurry area above the ankle:</b> this is where shoes differ most, because some shoes "
                     "have a tall shaft and most do not."])
        st.markdown("##### The four biggest patterns (eigenshoes)")
        html_block("shoe-caption",
                   '<span class="legend-sw" style="background:#C64342;"></span>red and '
                   '<span class="legend-sw" style="background:#245A9C;"></span>blue areas change in opposite '
                   'directions; white areas barely matter. The % is the share of all pixel variation.')
        show_fig(shoe_row([dict(vec=P["loadings"][:, k], title=f"PC{k + 1} ({ve[k]:.1f}%)", signed=True)
                           for k in range(4)], per=(2.6, 2.9)))
        reading(["<b>PC1 (brightness):</b> one colour over the whole shoe, so the biggest difference between photos "
                 "is how dark or bright the shoe is overall.",
                 "<b>PC2 (shaft height):</b> the ankle and shaft against the toe and heel, so a tall-shafted shoe "
                 "sits at one end and a low shoe at the other.",
                 "<b>PC3, PC4:</b> smaller contrasts between parts of the shoe. Details such as straps or open toes "
                 "are too small to appear among the biggest patterns."])
        learned("PCA does not know the categories. It ranks patterns by how much they vary across photos, so its "
                "biggest patterns are brightness and shaft height. <b>Whether a pattern helps to tell categories "
                "apart is a different question:</b> tab 2 answers it.")

    # ---- Tab 2 ----
    with t2:
        question("Question: using these patterns, which categories are recognised well, and why?")
        answer(f"Only {easiest.lower()} stand apart ({100 * P['loo_by_cat'][K - 1, ci]:.0f}% correct at K = {K}), "
               f"because they are the only category marked by one big pattern: a tall shaft (PC2). "
               f"The other categories share a low silhouette and overlap.")
        st.markdown("##### Each category on the two biggest patterns (PC1 and PC2)")
        top5_rows = [int(r) for r in find_similar(P, P["X"][q_row], K, cat_id)["rows"]]
        xy = P["scores"][:, :2]
        n_rows = int(np.ceil(len(cl) / 2))
        fig = make_subplots(rows=n_rows, cols=2, shared_xaxes=True, shared_yaxes=True,
                            subplot_titles=[f"<b>{c}</b>: {100 * P['loo_by_cat'][K - 1, i]:.0f}% correct at K = {K}"
                                            for i, c in enumerate(cl)],
                            vertical_spacing=0.12, horizontal_spacing=0.06)
        for i, c in enumerate(cl):
            r_, c_ = i // 2 + 1, i % 2 + 1
            is_c = P["cats"] == c
            first = i == 0
            hover = [f"ID: {a}<br>Category: {b}" for a, b in zip(P["ids"], P["cats"])]
            fig.add_trace(go.Scatter(x=xy[~is_c, 0], y=xy[~is_c, 1], mode="markers", name="Other categories",
                                     legendgroup="other", showlegend=first,
                                     marker=dict(color="#D5DBDF", size=4),
                                     text=[h for h, m in zip(hover, is_c) if not m], hoverinfo="text"),
                          row=r_, col=c_)
            fig.add_trace(go.Scatter(x=xy[is_c, 0], y=xy[is_c, 1], mode="markers", name=c,
                                     marker=dict(color=colors[c], size=5, opacity=0.8),
                                     text=[h for h, m in zip(hover, is_c) if m], hoverinfo="text"),
                          row=r_, col=c_)
            if top5_rows:
                fig.add_trace(go.Scatter(x=xy[top5_rows, 0], y=xy[top5_rows, 1], mode="markers",
                                         name="Top 5 matches", legendgroup="top5", showlegend=first,
                                         marker=dict(color="#E74C3C", size=11, symbol="circle-open",
                                                     line=dict(width=2)),
                                         text=[f"Match #{j + 1}<br>{hover[rr]}" for j, rr in enumerate(top5_rows)],
                                         hoverinfo="text"), row=r_, col=c_)
            fig.add_trace(go.Scatter(x=[xy[q_row, 0]], y=[xy[q_row, 1]], mode="markers",
                                     name="Selected photo", legendgroup="sel", showlegend=first,
                                     marker=dict(color="black", size=12, symbol="diamond",
                                                 line=dict(color="#FFD43B", width=2)),
                                     text=[f"Selected ID: {int(cat_id)}"], hoverinfo="text"),
                          row=r_, col=c_)
        fig.update_xaxes(title_text=f"PC1: brightness ({ve[0]:.1f}%)")
        fig.update_yaxes(title_text=f"PC2: shaft height ({ve[1]:.1f}%)")
        fig.update_layout(legend=dict(orientation="h", y=-0.08))
        show_plot(fig, height=720)
        reading(["Each panel colours one category; all other shoes are grey. The panel title is that category's "
                 "accuracy at the current K.",
                 f"<b>Boots</b> sit in the upper part (high PC2 = tall shaft), mostly apart from the grey cloud.",
                 "<b>Sandals, slippers and shoes</b> all sit in the lower part and overlap each other, so PC1 and "
                 "PC2 cannot separate them.",
                 "Black diamond = the selected shoe, red circles = its Top 5 matches. Hover over a dot to see its ID."])

        st.markdown("##### How each category differs from the average shoe")
        bound = float(max(np.max(np.abs(d)) for d in P["cat_diff"]))
        show_fig(shoe_row([dict(vec=P["cat_diff"][c], title=f"{cl[c]} - average", signed=True, bound=bound,
                                title_color=colors[cl[c]],
                                bottom=f"difference size {np.sqrt(np.mean(P['cat_diff'][c] ** 2)):.1f}")
                           for c in range(len(cl))], per=(2.4, 2.8)))
        reading(["Each image = the average shoe of one category minus the average of all shoes, on the same colour "
                 "scale (red = brighter, blue = darker than average).",
                 f"<b>Boots</b> show strong colours around the ankle and shaft: one clear feature marks them out.",
                 f"{cl[P['most_alike'][0][0]]} and {cl[P['most_alike'][0][1]]} differ from the average in the most "
                 f"similar way (correlation r = {P['most_alike'][1]:.2f}; 1 = identical pattern), so their average "
                 f"shapes are hard to tell apart.",
                 f"Difference size (under each image, average pixel difference): "
                 + ", ".join(f"{c} {np.sqrt(np.mean(P['cat_diff'][i] ** 2)):.1f}" for i, c in enumerate(cl))
                 + f". {cl[int(np.argmin([np.sqrt(np.mean(d ** 2)) for d in P['cat_diff']]))]} are the closest "
                   f"to the average shoe, so they have no strong pattern of their own."])

        st.markdown("##### So which PCs do separate each category?")
        pc_names = [f"PC{p + 1}" for p in range(P["pc_t"].shape[0])]
        y_max = 1.15 * float(P["pc_t"].max())
        nrow = int(np.ceil(len(cl) / 2))
        ft = make_subplots(rows=nrow, cols=2, subplot_titles=[f"<b>{c}</b>" for c in cl],
                           vertical_spacing=0.16, horizontal_spacing=0.06)
        for j, c in enumerate(cl):
            tv = P["pc_t"][:, j]
            top2 = set(P["best_t"][:, j].tolist())
            is_top = [p in top2 for p in range(len(pc_names))]
            ft.add_trace(go.Bar(x=pc_names, y=tv, showlegend=False,
                                marker_color=["#18BC9C" if t else "#BDC3C7" for t in is_top],
                                text=[f"{v:.1f}" if t else "" for v, t in zip(tv, is_top)],
                                textposition="outside", cliponaxis=False,
                                hovertext=[f"{c} vs. all other shoes<br>{pc_names[p]}: |t| = {tv[p]:.1f}"
                                           for p in range(len(pc_names))], hoverinfo="text"),
                         row=j // 2 + 1, col=j % 2 + 1)
            ft.update_yaxes(range=[0, y_max], row=j // 2 + 1, col=j % 2 + 1)
        ft.update_layout(barmode="group")
        show_plot(ft, height=450)
        best = P["pc_t"].max(axis=0)
        top_pc = P["best_t"][0]
        strong = int(np.argmax(best))
        others = [j for j in range(len(cl)) if j != strong]
        reading(["Each panel compares one category with all other shoes on PC1–PC10. A taller bar (larger |t|) means "
                 "the category sits further from the other shoes on that PC. Green = that category's top 2 PCs "
                 "(value on top).",
                 "<b>All four panels use the same scale,</b> so the bars can be compared between categories.",
                 f"{badge(cl[strong], colors)} are set apart by one PC: PC{top_pc[strong] + 1} reaches "
                 f"|t| = {best[strong]:.1f}.",
                 "For the others even the best PC is much smaller: "
                 + ", ".join(f"{badge(cl[j], colors)} PC{top_pc[j] + 1} {best[j]:.1f}" for j in others)
                 + f" ({100 * min(best[j] for j in others) / best[strong]:.0f}% to "
                 f"{100 * max(best[j] for j in others) / best[strong]:.0f}% of the {cl[strong].lower()}' "
                 f"PC{top_pc[strong] + 1}). Every other PC is lower still.",
                 f"<b>So no single PC, or pair of PCs, separates sandals, shoes and slippers.</b> Using only each "
                 f"category's top 2 PCs reaches just {100 * acc[6, 0]:.0f}%, and giving them 3 times the weight "
                 f"adds {100 * (acc[5, 0] - acc[4, 0]):.1f} points (tab 4)."])

        st.markdown("##### Where the wrong predictions go (confusion matrix)")
        cm = confusion_matrix(P, K)
        pctm = 100 * cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        fc = go.Figure(go.Heatmap(z=pctm, x=cl, y=cl, colorscale=[[0, "#FFFFFF"], [1, "#2A9D8F"]],
                                  zmin=0, zmax=100, colorbar=dict(title="% of row")))
        ann = []
        for r_ in range(len(cl)):
            for c_ in range(len(cl)):
                ann.append(dict(x=cl[c_], y=cl[r_], showarrow=False,
                                text=f"{cm[r_, c_]}<br>({pctm[r_, c_]:.0f}%)",
                                font=dict(color="white" if pctm[r_, c_] > 55 else "#264653")))
        fc.update_layout(annotations=ann, xaxis=dict(title="Predicted category", side="top"),
                         yaxis=dict(title="Real category", autorange="reversed"))
        show_plot(fc, height=380)
        off = cm.astype(float).copy()
        np.fill_diagonal(off, 0)
        fr, to = np.argwhere(off.T == off.max())[0][::-1]  # first maximum, column by column (as R)
        items = []
        for r_ in range(len(cl)):
            row = cm[r_].astype(float)
            wrong = row.copy()
            wrong[r_] = -1
            txt = f"{100 * row[r_] / row.sum():.0f}% correct"
            if row.sum() - row[r_] > 0:
                mx = int(np.argmax(np.where(np.arange(len(cl)) == r_, -1, row)))
                txt += (f"; most mistakes are predicted as {cl[mx]} ({int(row[mx])} of "
                        f"{int(row.sum() - row[r_])} mistakes).")
            items.append(f"{badge(cl[r_], colors)} {txt}")
        extra = (" A sandal can look like a slipper with holes, but a slipper rarely looks like a sandal."
                 if cl[fr] == "Sandals" and cl[to] == "Slippers" else "")
        items.append(f"<b>Mistakes are one-sided:</b> {cm[fr, to]} {cl[fr].lower()} are predicted as "
                     f"{cl[to].lower()}, but only {cm[to, fr]} {cl[to].lower()} are predicted as "
                     f"{cl[fr].lower()}.{extra}")
        reading(["Rows = real category, columns = predicted category, using the 5 nearest neighbours at the current K "
                 "(each shoe is left out of its own search). The diagonal is correct; darker cells off the diagonal "
                 "show which categories are confused."] + items)
        learned("Classification works when a category's defining feature is also one of PCA's biggest patterns: "
                "the shaft of a boot is PC2. <b>When the difference is small and varies from shoe to shoe (sandal "
                "straps, slipper shapes),</b> the categories overlap and the 5 nearest neighbours often vote for the "
                "wrong one, mostly in one direction: a sandal looks like a slipper with holes, but a slipper rarely "
                "looks like a sandal. Their differences live in smaller PCs (for example PC3 and PC6 for shoes), "
                "which is why many PCs are needed (tab 3) and why giving those PCs more weight helps a little (tab 4).")

    # ---- Tab 3 ----
    with t3:
        question("Question: if some categories are hard, does adding more PCs help?")
        answer(f"No. Overall accuracy levels off at about {100 * P['loo_overall'][best_k - 1]:.0f}% (best K = {best_k}), "
               f"and {hardest.lower()} even get worse with more PCs: {100 * hard_curve.max():.0f}% at "
               f"K = {int(np.argmax(hard_curve)) + 1}, {100 * hard_curve[-1]:.0f}% at K = {P['k_max']}.")
        st.markdown("##### Accuracy for each category as K grows")
        ks = np.arange(1, P["k_max"] + 1)
        fa = go.Figure()
        fa.add_trace(go.Scatter(x=ks, y=100 * P["loo_overall"], mode="lines", name="Overall",
                                line=dict(color="black", width=4),
                                hovertext=[f"Overall<br>K = {k}: {100 * v:.1f}%" for k, v in zip(ks, P["loo_overall"])],
                                hoverinfo="text"))
        for j, c in enumerate(cl):
            acc_c = 100 * P["loo_by_cat"][:, j]
            fa.add_trace(go.Scatter(x=ks, y=acc_c, mode="lines", name=c,
                                    line=dict(color=colors[c], width=2, dash="dash"),
                                    hovertext=[f"{c}<br>K = {k}: {v:.1f}%" for k, v in zip(ks, acc_c)],
                                    hoverinfo="text"))
        fa.add_vline(x=K, line_dash="dot", line_color="#E76F51", annotation_text=f"Selected K={K}")
        fa.add_vline(x=best_k, line_dash="dash", line_color="grey", annotation_text=f"Best K={best_k}")
        fa.update_layout(xaxis_title="Number of PCs (K)", yaxis_title="Leave-one-out accuracy (%)",
                         yaxis_range=[0, 100], legend=dict(orientation="h", y=-0.2))
        show_plot(fa, height=420)
        items = [f"{badge(c, colors)} best {100 * P['loo_by_cat'][:, j].max():.0f}% at K = "
                 f"{int(np.argmax(P['loo_by_cat'][:, j])) + 1}; {100 * P['loo_by_cat'][best_k - 1, j]:.0f}% at the "
                 f"best overall K = {best_k}; {100 * P['loo_by_cat'][-1, j]:.0f}% at K = {P['k_max']}."
                 for j, c in enumerate(cl)]
        reading([f"Each line is the leave-one-out accuracy for K = 1 to {P['k_max']} (computed once in advance). "
                 "Hover to see exact values; click a legend item to hide a line.",
                 f"Overall accuracy rises quickly up to about K = 10–20, then stays flat around "
                 f"{100 * P['loo_overall'][best_k - 1]:.0f}%. The best overall K ({best_k}) is a compromise "
                 f"between categories:"] + items)

        st.markdown("##### The selected shoe rebuilt from K patterns")
        cum = np.cumsum(ve)
        kk = sorted(set([1, 5, best_k, min(50, P["k_max"]), K]))
        kk = [k for k in kk if k <= P["k_max"]]
        items6 = [dict(vec=P["X"][q_row], title=f"Original\n(ID {int(cat_id)})", bottom="all 4,096 pixels")]
        for k in kk:
            lab = [x for x, ok in (("best K", k == best_k), ("selected", k == K)) if ok]
            items6.append(dict(vec=reconstruct(P, P["X"][q_row], k),
                               title=f"K = {k}" + (f"\n({', '.join(lab)})" if lab else ""),
                               bottom=f"{cum[k - 1]:.0f}% variation"))
        show_fig(shoe_row(items6, per=(2.2, 2.6)))
        reading(["Small K keeps only the silhouette; details come back as K grows. The % under each image is how "
                 "much of all pixel variation those K patterns keep.",
                 "The pictures keep improving after the best K, but accuracy (above) does not: most added details "
                 "differ between individual shoes, not between categories."])

        st.markdown("##### What PCA throws away: sandals lose the most")
        lost_vals = 100 * P["lost_by_cat"][K - 1]
        order = np.argsort(lost_vals, kind="stable")
        fl = go.Figure(go.Bar(x=[cl[i] for i in order], y=lost_vals[order],
                              marker_color=[colors[cl[i]] for i in order],
                              text=[f"{v:.0f}%" for v in lost_vals[order]], textposition="outside",
                              cliponaxis=False,
                              hovertemplate="%{x}: %{y:.1f}% of detail lost<extra></extra>"))
        fl.update_layout(title=f"Average detail lost at K = {K}", yaxis=dict(title="Detail lost (%)", range=[0, 100]),
                         xaxis_title="", showlegend=False)
        lc, rc = st.columns([5, 7])
        with lc:
            show_plot(fl, height=300)
        with rc:
            items_l = []
            for name, sid in LOST_EXAMPLES:
                if sid not in P["row_of"]:
                    continue
                row = P["row_of"][sid]
                items_l.append(dict(vec=P["X"][row], title=f"{name} {sid}\noriginal"))
                items_l.append(dict(vec=reconstruct(P, P["X"][row], K), title=f"rebuilt from K = {K}",
                                    bottom=f"{100 * P['lost_share'][row, K - 1]:.0f}% detail lost"))
            if items_l:
                show_fig(shoe_row(items_l, per=(2.0, 2.6)))
        lost_sorted = [(cl[i], lost_vals[i]) for i in order]
        reading(["Detail lost = how much of a shoe's difference from the average shoe is missing after it is rebuilt "
                 "from K PCs (0% = perfect copy). The bars follow the K slider.",
                 f"At K = {K}: " + ", ".join(f"{badge(c, colors)} {v:.0f}%" for c, v in lost_sorted)
                 + f". {lost_sorted[-1][0]} lose the most and {lost_sorted[0][0].lower()} the least.",
                 "<b>Sandal 116:</b> the open gaps between the straps are filled in, so the rebuilt sandal looks like a "
                 "closed boot. Straps and holes are small and differ from sandal to sandal, so they are the first "
                 "details PCA drops.",
                 "Shoe Search compares only these rebuilt versions, so a sandal without its holes is easily matched "
                 "with slippers or shoes."])
        learned("More detail is not more useful information. After the best K, extra PCs mostly add details that "
                "differ from shoe to shoe, so they can even hurt a hard category. Sandals suffer most: their defining "
                "feature (open straps) is exactly the kind of detail PCA drops first. <b>More PCs cannot fix this. "
                "Tab 4 tests whether a better way of using the PC scores can.</b>")

    # ---- Tab 4 ----
    with t4:
        question("Question: the PC scores stay the same. Can a better way of using them fix the hard categories?")
        best_m = int(np.argmax(acc[:, 0]))
        std_gain = 100 * (acc[4, 0] - acc[0, 0])
        answer(f"A little. Giving every PC the same weight raises accuracy by {std_gain:.1f} points, and the best idea "
               f"({METHOD_NAMES[best_m]}) reaches {100 * acc[best_m, 0]:.1f}%, up from {100 * acc[0, 0]:.1f}%. "
               f"But no idea goes above {np.ceil(100 * acc[:, 0].max()):.0f}%: the limit is in the images, not in the method.")
        st.markdown("##### The ideas we tried")
        html_block("shoe-caption", html_table(
            ["Idea", "What we changed", "Why we tried it"],
            [["<b>Change the vote</b>", "Ask 3 or 9 nearest shoes instead of 5, or let closer shoes count more.",
              "Maybe 5 votes are too few or too many, and ties (2 : 2 : 1) are decided by a fixed rule."],
             ["<b>Listen to the small PCs</b>", "Divide each PC score by that PC's standard deviation, so 1 unit means "
              "'1 standard deviation away' on every PC. Like comparing people by height in cm and weight in tonnes: "
              "without rescaling, the measure with the bigger numbers decides alone.",
              "PC1 and PC2 have the widest scores and decide most of the distance, but tab 2 shows that the other "
              "categories are separated by smaller PCs."],
             ["<b>5-check</b>", "Classify each shoe 4 times, each time assuming one category and giving its top 2 PCs "
              "(by |t|) 3 times more weight. The assumed category that gets the most votes from its own check wins.",
              "Each category has its own best PCs (tab 2), so each check looks at the shoe the way that category is "
              "best recognised."],
             ["<b>Use only each category's best PCs</b>", "One-vs-rest: each category decides 'is it me?' using only "
              "its top 2 PCs.", "If a category is defined by 2 PCs, maybe the other PCs only add noise."]]))

        st.markdown("##### How standardizing changes the distance: an example")
        sds = np.std(P["scores"][:, [0, 5]], axis=0, ddof=1)
        diff = np.array([1000.0, 500.0])
        raw = diff ** 2
        zz = (diff / sds) ** 2
        st.markdown("Distance between two shoes = square root of (PC1 difference)² + (PC2 difference)² + … . "
                    "Suppose shoes A and B differ by 1,000 on PC1 and by 500 on PC6:")
        html_block("shoe-caption", html_table(
            ["", "Score difference", "Current: difference squared", "Usual spread (SD)", "In SDs",
             "Standardized: (in SDs) squared"],
            [["PC1", f"{1000:,}", f"{raw[0]:,.0f} ({100 * raw[0] / raw.sum():.0f}% of the distance)",
              f"{round(sds[0]):,}", f"{diff[0] / sds[0]:.2f}",
              f"{zz[0]:.2f} ({100 * zz[0] / zz.sum():.0f}% of the distance)"],
             ["PC6", f"{500:,}", f"{raw[1]:,.0f} ({100 * raw[1] / raw.sum():.0f}% of the distance)",
              f"{round(sds[1]):,}", f"{diff[1] / sds[1]:.2f}",
              f"{zz[1]:.2f} ({100 * zz[1] / zz.sum():.0f}% of the distance)"]]))
        reading_std = [
            f"Current: PC1 scores are spread much wider (SD {round(sds[0]):,}) than PC6 scores "
            f"(SD {round(sds[1]):,}), so the PC1 difference takes {100 * raw[0] / raw.sum():.0f}% of the distance "
            f"and PC6 is almost ignored.",
            f"But 1,000 on PC1 is only {diff[0] / sds[0]:.1f} usual steps, while 500 on PC6 is "
            f"{diff[1] / sds[1]:.1f} usual steps: the shoes really differ more on PC6.",
            f"Standardized: each difference is first divided by that PC's SD (like standard scores in exams), so PC6 "
            f"now takes {100 * zz[1] / zz.sum():.0f}% of the distance.",
            "This matters because tab 2 shows that sandals, shoes and slippers are separated by small PCs (PC3, PC4, "
            "PC6), which the current distance hardly hears."]
        html_block("xp-reading", "<ul>" + "".join(f"<li>{x}</li>" for x in reading_std) + "</ul>")

        st.markdown("##### Where the 5-check weights come from: a t-test for each category")
        st.markdown("For every category we ran a t-test on each PC: does this category's average PC score differ from "
                    "the average of all other shoes? A bigger |t| means the PC separates that category more clearly. "
                    "The top 2 PCs of each category (the green bars in the tab 2 graph) are the ones the 5-check gives "
                    "3 times more weight:")
        wl, wr = st.columns(2)
        with wl:
            html_block("shoe-caption", html_table(
                ["Check", "PCs weighted x3", "Their |t|"],
                [[f"Assume {c}", f"PC{P['best_t'][0, j] + 1}, PC{P['best_t'][1, j] + 1}",
                  f"{P['pc_t'][P['best_t'][0, j], j]:.1f}, {P['pc_t'][P['best_t'][1, j], j]:.1f}"]
                 for j, c in enumerate(cl)]))
        with wr:
            html_block("xp-reading", '<span class="xp-label">How the t-test is used</span><ul>'
                       "<li>t = (category average − average of the rest) / standard error, using Welch's t-test "
                       "(the two groups may have different spreads).</li>"
                       "<li>In tab 2 (same scale for every category), only the boots' PC2 is really tall. The best PCs "
                       "of sandals, shoes and slippers are 2 to 3 times smaller, so even with 3 times the weight they "
                       "change the result only a little.</li>"
                       "<li>In each check, the shoe is compared again with these 2 PCs counted 3 times; the category "
                       "that most often wins its own check is the answer.</li></ul>")

        st.markdown(f"##### Leave-one-out accuracy of each idea (K = {best_k}, the best K)")
        view = st.radio("View accuracy for:", ["Overall"] + cl, horizontal=True, key="xp_method_view")
        col = 0 if view == "Overall" else 1 + cl.index(view)
        vals = 100 * acc[:, col]
        now = vals[0]
        names_ord = list(reversed(METHOD_NAMES))
        vmap = {n: vals[i] for i, n in enumerate(METHOD_NAMES)}
        colors_bar = []
        for n in names_ord:
            if n == METHOD_NAMES[0]:
                colors_bar.append("#264653")
            elif vmap[n] > now + 0.5:
                colors_bar.append("#2A9D8F")
            elif vmap[n] < now - 0.5:
                colors_bar.append("#E76F51")
            else:
                colors_bar.append("#A8B5BF")
        fm = go.Figure(go.Bar(x=[vmap[n] for n in names_ord], y=names_ord, orientation="h",
                              marker_color=colors_bar, text=[f"{vmap[n]:.1f}%" for n in names_ord],
                              textposition="outside", cliponaxis=False,
                              hovertext=[f"{n}<br>{METHOD_GROUPS[n]}<br>{view} accuracy: {vmap[n]:.1f}% "
                                         f"({vmap[n] - now:+.1f} vs. now)" for n in names_ord],
                              hoverinfo="text"))
        fm.add_vline(x=now, line_dash="dash", line_color="#264653")
        fm.update_layout(xaxis=dict(title=f"{view} accuracy (%)", range=[0, 105]), yaxis=dict(title=""),
                         margin=dict(l=10))
        show_plot(fm, height=420)
        vbest = int(np.argmax(vals))
        reading(["Each bar is one idea; the dashed line is the current method. Teal = better than now, coral = worse. "
                 "Choose a category above to see its accuracy only.",
                 f"{view}: the current method gets {now:.1f}%; the best idea is {METHOD_NAMES[vbest]} with "
                 f"{vals[vbest]:.1f}%."])
        with st.expander("Show all numbers"):
            rows = [[METHOD_GROUPS[n], n] + [f"{100 * v:.1f}%" for v in acc[i]] for i, n in enumerate(METHOD_NAMES)]
            html_block("shoe-caption", html_table(["Idea", "Method", "Overall"] + cl, rows))
            st.caption("Each shoe is classified without itself, like Step 7. The ideas were chosen and tested on "
                       "the same 2,000 shoes, so small gains (1-2 percentage points) may not hold on new photos.")
        learned("Using the scores better helps a little: giving the small PCs a voice is the only idea that clearly "
                "beats the current method. Changing the vote changes almost nothing, and using only 2 PCs per category "
                "loses too much information. <b>Every idea stops below about 80%, and sandals stay near 60%.</b> The "
                "missing information (straps, colour, material) is not in the 64 × 64 grayscale photos, so the next "
                "step is better images (higher resolution, colour) or an image model, not another way of voting.")


def confusion_matrix(P, K):
    S = P["scores"][:, :K]
    D = sq_dist(S)
    nb = np.argsort(D, axis=1, kind="stable")[:, :NEIGHBORS]
    pred = vote_codes(P["truth"][nb], P["n_cat"])
    cm = np.zeros((P["n_cat"], P["n_cat"]), dtype=int)
    for t_, p_ in zip(P["truth"], pred):
        cm[t_, p_] += 1
    return cm


def render_upload(P, K):
    colors = P["cat_colors"]
    cl = P["cat_levels"]
    u1, u2 = st.columns([5, 7])
    with u1:
        up = st.file_uploader("Choose a PNG or JPG image", type=["png", "jpg", "jpeg"])
        flip = st.checkbox("Flip left-right (if your shoe faces the other way)", value=False)
        html_block("shoe-caption", "<b>For the best result:</b> one shoe seen from the side, on a white or plain "
                                   "light background, filling most of the photo. The catalogue photos are like this, "
                                   "so other photos can match poorly.")
    if up is None:
        return
    try:
        img = Image.open(up)
        vec = image_to_vector(img, flip=flip)
    except Exception:
        st.error("Could not read this image. Please upload a PNG or JPG file.")
        return
    res = find_similar(P, vec, K)
    rows = res["rows"]
    cats = [P["cats"][r] for r in rows]
    uniq = list(dict.fromkeys(cats))
    counts = {c: cats.count(c) for c in uniq}
    with u2:
        m1, m2 = st.columns(2)
        with m1:
            st.markdown(vbox("Predicted category", badge(res["pred"], colors), bg=colors[res["pred"]],
                             fg="#FFFFFF"), unsafe_allow_html=True)
        with m2:
            st.markdown(vbox("Nearest distance", f"{res['dist'][0]:.1f}",
                             f"ID {int(P['ids'][rows[0]])} at K = {K}"), unsafe_allow_html=True)
        st.markdown("**Votes:** " + " &nbsp; ".join(f"{badge(c, colors)} {counts[c]}" for c in uniq),
                    unsafe_allow_html=True)
    p1, p2 = st.columns(2)
    with p1:
        show_fig(shoe_row([dict(vec=vec, title="What the app sees (64 × 64 grayscale)")], per=(3.0, 3.0)))
    with p2:
        show_fig(shoe_row([dict(vec=reconstruct(P, vec, K), title=f"Rebuilt from K = {K} PCs")], per=(3.0, 3.0)))
    st.subheader("Top 5 Most Similar Catalogue Shoes")
    show_fig(shoe_row([dict(vec=P["X"][rows[j]],
                            title=f"#{j + 1} ID {int(P['ids'][rows[j]])}\n{cats[j]}",
                            bottom=f"Distance = {res['dist'][j]:.2f}") for j in range(NEIGHBORS)]))
    html_block("shoe-caption", "Distance = Euclidean distance between the K PC scores of your photo and of each "
                               "catalogue shoe (smaller = more similar).")


def render_pca(P, K, cat_id):
    s_tab, e_tab, u_tab = st.tabs(["Shoe Search", "Explain PCA", "Upload"])
    with s_tab:
        render_shoe_search(P, K, cat_id)
    with e_tab:
        render_explain(P, K, cat_id)
    with u_tab:
        st.subheader("Upload your own shoe photo")
        render_upload(P, K)


# ==============================================================================
# UI: DATA 1 TAB (cache-based; scene analysis and the appendix need the R helper files)
# ==============================================================================
def render_data1(D1):
    st.markdown('<div class="d2-title">How pop-like have Korean songs become?</div>', unsafe_allow_html=True)
    st.caption("We counted the lyrics of the Melon year-end charts and the Billboard Year-End Hot 100 from "
               "2006–2025 in 18 emotions and compared them.")
    if D1 is None:
        st.warning("Data 1 cache (`pre_final_final/cache/results_py/meta.json`) not found. Run "
                   "`Rscript export_r_cache.R` once in the project root to export `results.rds`.")
        return
    meta = D1["meta"]
    E = meta["EMO"]
    years = meta["years"]
    eng_ym = meta["conf"]["valid"]["eng"]["ym"]
    engemo_yr = meta["engemo"]["yr"]
    t1, t2, t3, t4 = st.tabs(["1. Direction & Topic", "2. Insights", "3. Analysis Process", "Recommendations"])

    with t1:
        st.header("1. Are K-pop and Billboard songs growing closer emotionally?")
        st.subheader("The question carried over from Project 2")
        c1, c2 = st.columns(2)
        with c1:
            st.write("In Project 2, we looked at how the share of English lyrics in songs released in Korea has grown, "
                     "and analyzed how pop-like Korean songs are becoming.")
            st.write("This project keeps the same question, but also considers the emotions the lyrics express, to "
                     "look more deeply at the relationship between English lyrics and emotion.")
            st.markdown(vbox("English share of lyrics (2006 → 2025)", f"{eng_ym[0]:.0f}% → {eng_ym[-1]:.0f}%"),
                        unsafe_allow_html=True)
            st.markdown(vbox("English share of emotion words (2006 → 2025)",
                             f"{100 * engemo_yr[0]:.0f}% → {100 * engemo_yr[-1]:.0f}%"), unsafe_allow_html=True)
        with c2:
            st.markdown("#### English in K-pop lyrics (yearly average)")
            fe = go.Figure()
            fe.add_trace(go.Scatter(x=years, y=eng_ym, mode="lines+markers", name="English share of all lyrics",
                                    line=dict(color="#e3120b")))
            fe.add_trace(go.Scatter(x=years, y=[100 * v for v in engemo_yr], mode="lines+markers",
                                    name="English share of emotion words", line=dict(color="#2e6f8e")))
            fe.update_layout(yaxis_title="%", legend=dict(orientation="h", y=-0.2))
            show_plot(fe, height=320)
            st.caption("Red: English share of all lyrics. Blue: English share of emotion words.")
        html_block("card-box", "<b>Stage 1 conclusion</b> Both English lyrics and English emotion words grew in Korean "
                               "songs. → Then did the <b>emotions</b> songs express also come to resemble pop songs?")

        st.subheader("Two analyses")
        a1, a2 = st.columns(2)
        with a1:
            html_block("card-box", "<h4>Emotion analysis</h4>We counted the emotion words in lyrics into 18 emotions "
                       "(Hu &amp; Downie classification) and built emotion shares for each song. We look at how "
                       "different the emotion mix of K-pop and pop songs is (the emotion distribution gap) and at the "
                       "role of English lyrics.<p class='shoe-caption'><i>Steps ①–③</i></p>")
        with a2:
            html_block("card-box", "<h4>Scene analysis</h4>From the Korean words in the lyrics, we found the scenes "
                       "songs depict (11 scenes, such as <i>이별의 아픔</i> and <i>자기 주장·당당함</i>) with TF-IDF + NMF. "
                       "We look at which scenes' songs grew or shrank and how that changed the emotion distribution "
                       "gap.<p class='shoe-caption'><i>Steps ④–⑥</i></p>")
        ov = meta.get("overview")
        if ov:
            n_m = meta.get("n", {}).get("M", "")
            n_b = meta.get("n", {}).get("B", "")
            st.markdown(f"The analysis covers **{n_m}** Melon K-pop songs and **{n_b}** Billboard songs. We removed "
                        "foreign pop songs that charted on Melon and songs with no emotion words at all.")
        st.subheader("Data resources: preprocessing and dictionaries by analysis")
        st.caption("Choose an analysis to see its preprocessing steps together with its data resources (the emotion "
                   "dictionary or the scene categories).")
        dv = st.radio("Data resource", ["Emotion analysis", "Scene analysis"], horizontal=True,
                      label_visibility="collapsed", key="d1_dictview")
        if dv == "Emotion analysis":
            st.markdown("**1. Preprocessing.** Simply counting emotion words causes two problems, so the same "
                        "corrections were applied to every result of the emotion analysis: chorus repetition counts "
                        "one emotion many times in a song, and songs with few emotion words are decided by one word. "
                        "The corrections are a log correction and smoothing (α = 2).")
            st.markdown("**2. Data resource: 18 emotions and the emotion dictionary.** We followed the music emotion "
                        "classification of Hu & Downie (2010). Korean and English words were collected separately for "
                        "each emotion, so Korean and English lyrics are counted in the same 18 emotions. The Korean "
                        "lyric words are shown as they are, in Korean.")
            if D1["dict"] is not None:
                st.dataframe(D1["dict"], hide_index=True, width="stretch")
        else:
            st.info("The scene analysis (scene categories, preprocessing, top words and scene cards) is built from "
                    "the R helper files in pre_final_final/R/. They are not part of this Python port yet.")

    with t2:
        st.markdown('<div class="insight-box"><div class="lab">The final insight from this analysis</div>'
                    '<div class="head">Over the past 20 years, K-pop\'s emotions have moved closer to pop songs.</div>'
                    "<b>Emotion (①–③)</b><ul><li>It is not that Korean lyrics came to resemble pop songs.</li>"
                    "<li>The share of <b>English lyrics, whose emotion mix differs from Korean lyrics</b>, grew.</li></ul>"
                    "<b>Scene (④–⑤)</b><ul><li><b>이별</b> songs, whose emotions differ most from pop, <b>shrank.</b></li>"
                    "<li>Within the same scene, <b>English grew.</b> <b>당당함</b> songs came to sing <b>신남</b>·"
                    "<b>자신감</b> in English.</li></ul></div>", unsafe_allow_html=True)
        st.subheader("Answers from the sub-topics")
        if D1["cfemo"] is not None:
            st.markdown("**Emotion analysis: which emotions moved as the English share grew (2021–2025)**")
            st.dataframe(D1["cfemo"], hide_index=True, width="stretch")
        st.markdown('<div class="card-box"><b>How pop-like have Korean songs become?</b><br>'
                    "① English lyrics grew, ② the emotion mix moved toward Billboard accordingly (Billboard stayed put), "
                    "and ③ because English lyrics differ from Korean lyrics in emotion mix, the gap with Billboard "
                    "narrowed in 10 emotions as their share grew. The Korean lyrics themselves stayed the same.<br><br>"
                    "<b>So the relationship between the two charts is closer to ‘grafting’ than to ‘convergence’.</b> "
                    "K-pop attached English lyrics carrying different emotions from its Korean lyrics, while leaving "
                    "the Korean lyrics themselves as they were. As a result, a single K-pop song now carries both "
                    "Billboard's emotions and the emotions of Korean songs.</div>", unsafe_allow_html=True)
        st.markdown('<div class="card-box"><b>Seen through scenes</b> 이별 songs, which had more 슬픔 than pop songs, '
                    "shrank (④), and within the same scene English grew; the 당당함 scene is the clearest case (⑤). "
                    "But not every emotion moved closer. 몽환 actually came to exceed pop songs, and half of that came "
                    "from 자연·풍경 songs (⑥).</div>", unsafe_allow_html=True)
        html_block("card-box", "<h4>Limitations and open questions</h4>"
                   "<b>Emotion (①–③)</b><ul><li><b>Open question</b> 희망·진심 remain lower than in Billboard even when "
                   "sung in English. This gap, which language does not explain, is a distinctive trait left in K-pop.</li></ul>"
                   "<b>Scene (④–⑥)</b><ul><li><b>It does not prove causes.</b> Contributions in the scene analysis are a "
                   "calculation that splits the narrowed gap. The decline of 이별 songs and the rise of English happened "
                   "together in the same period.</li>"
                   "<li><b>We compared the first and last periods.</b> The scene analysis compared 2006–10 with 2021–25.</li>"
                   "<li><b>Scenes were found from Korean words and named by the team.</b> Each song uses only one dominant scene.</li></ul>")
        html_block("card-box", "<h4>Applying the conclusions → Service</h4>We built recommendation features using both "
                   "analyses. ‘Each scene carries different emotions’ from the scene analysis is used in Feature 1, and "
                   "‘English and Korean lyrics differ in emotion mix’ from the emotion analysis is used in Feature 2. "
                   "Both features show the best top 5 K-pop songs.<ul><li><b>Feature 1 (Find by scene and emotion)</b>: "
                   "Choose a scene in the song and the emotion you want to feel, and it picks the 5 K-pop songs of that "
                   "scene with the strongest chosen emotion.</li><li><b>Feature 2 (Find by a pop song you like)</b>: Choose "
                   "a Billboard song, and it finds the 5 K-pop songs with the most similar emotion mix, and shows whether "
                   "that similarity comes from the English or the Korean lyrics.</li></ul>")

    with t3:
        st.caption("Steps ①–③ are the emotion analysis. Steps ④–⑥ (scene analysis) are not in this port yet.")
        st.subheader("① Korean songs' emotions are coming to resemble pop songs' emotions")
        if D1["conv_tab"] is not None:
            cv = D1["conv_tab"]
            fc = go.Figure(go.Scatter(x=cv["year"], y=cv["full"], mode="lines+markers",
                                      line=dict(color="#e3120b"), name="Distance"))
            fc.update_layout(title="Distance between K-pop average and Billboard average",
                             yaxis_title="Distance (1 - cosine similarity)")
            show_plot(fc, height=320)
        if D1["moved_tab"] is not None:
            mv = D1["moved_tab"]
            fm = go.Figure()
            fm.add_trace(go.Scatter(x=mv["year"], y=mv["K"], mode="lines+markers",
                                    name="K-pop → Billboard 20-yr avg", line=dict(color="#e3120b")))
            fm.add_trace(go.Scatter(x=mv["year"], y=mv["B"], mode="lines+markers",
                                    name="Billboard → K-pop 20-yr avg", line=dict(color="#2e6f8e")))
            fm.update_layout(title="Who moved closer? (K-pop moved; Billboard stayed put)")
            show_plot(fm, height=320)
        st.subheader("② Counterfactual: What if the English share had not grown?")
        if D1["cf"] is not None:
            cf = D1["cf"]
            fcf = go.Figure()
            fcf.add_trace(go.Bar(x=cf["period"], y=cf["actual"], name="Actual distance", marker_color="#e3120b"))
            fcf.add_trace(go.Bar(x=cf["period"], y=cf["frozen"],
                                 name=f"English fixed at {100 * meta['cf_s0']:.0f}%", marker_color="#A8B5BF"))
            fcf.update_layout(barmode="group", yaxis_title="Distance to Billboard")
            show_plot(fcf, height=360)
        st.subheader("③ Emotion profile by language part")
        if D1["engemo_prof"] is not None:
            prof = D1["engemo_prof"]
            fp = go.Figure()
            for r_lbl, disp, col_hex in [("bb", "Billboard", "#2e6f8e"), ("en", "K-pop English part", "#e3120b"),
                                         ("ko", "K-pop Korean part", "#f0b4b0")]:
                if r_lbl in prof.index:
                    fp.add_trace(go.Bar(x=E, y=100.0 * prof.loc[r_lbl, E].values, name=disp, marker_color=col_hex))
            fp.update_layout(barmode="group", yaxis_title="Share (%)")
            show_plot(fp, height=400)
        if D1["cfemo"] is not None:
            st.subheader("③-2. Which emotions moved as the English share grew (2021–2025)")
            st.dataframe(D1["cfemo"], hide_index=True, width="stretch")

    with t4:
        st.subheader("Find K-pop songs by a pop song you like (Feature 2)")
        SB, SM = D1["songs_B"], D1["songs_M"]
        QB = SB[E].values.astype(float)
        CM = SM[E].values.astype(float)
        labels = [f"{t} – {a} ({y})" for t, a, y in zip(SB["title"], SB["artist"], SB["year"])]
        sel = st.selectbox("Choose a Billboard song:", range(len(labels)), format_func=lambda i: labels[i],
                           key="d1_bsong")
        r = billboard_recs(QB, CM, sel)
        o = np.argsort(-r["p"])
        st.markdown(f"**Selected:** {labels[sel]} · Top emotion: {E[o[0]]} ({100 * r['p'][o[0]]:.0f}%)")
        rows = []
        for k, j in enumerate(r["picks"]):
            w_en = float(D1["enM"][j] @ r["p"])
            w_ko = float(D1["koM"][j] @ r["p"])
            en_c = 100 * w_en / (w_en + w_ko) if (w_en + w_ko) > 0 else 0.0
            rows.append({"Rank": k + 1, "Title": SM["title"].iloc[j], "Artist": SM["artist"].iloc[j],
                         "Year": int(SM["year"].iloc[j]), "Top Emotion": E[int(np.argmax(CM[j]))],
                         "Cosine Similarity": f"{100 * r['sim'][j]:.1f}%",
                         "Similarity from English Lyrics": f"{en_c:.0f}%"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("We keep only Melon K-pop songs with the same top emotion, then pick the 5 with the highest "
                   "cosine similarity of the 18 emotion shares.")
        if D1["sc_songs"] is not None:
            st.divider()
            st.subheader("Find K-pop songs by scene and emotion (Feature 1)")
            sc = D1["sc_songs"]
            scenes = sorted(sc["scene"].dropna().unique().tolist())
            s1, s2, s3 = st.columns(3)
            scene = s1.selectbox("① Scene in the song", scenes, key="d1_scene")
            emo = s2.selectbox("② Emotion you want to feel", E,
                               index=E.index("Sad") if "Sad" in E else 0, key="d1_emo")
            lo, hi = s3.slider("③ English share (%)", 0, 100, (0, 100), step=5, key="d1_eng")
            pool = sc[(sc["scene"] == scene) & (sc["eng_pct"] >= lo) & (sc["eng_pct"] <= hi)]
            pool = pool.sort_values(emo, ascending=False).head(5)
            st.caption("Approximation of the R helper sc_recommend(): dominant scene, English-share range, then "
                       "the highest share of the chosen emotion.")
            if pool.empty:
                st.warning("No candidate songs in this English-share range.")
            else:
                st.dataframe(pool[["title", "artist", "year", "scene", emo, "eng_pct"]],
                             hide_index=True, width="stretch")
    st.info("Appendix (scene plots, recommendation method and validation) is not in this Python port yet.")


# ==============================================================================
# UI: DATA 2 TAB (Incheon airport routes)
# ==============================================================================
def render_data2(R):
    D2 = build_d2(R)
    K2 = D2["key"]
    season = D2["season"]
    st.markdown('<div class="d2-title">Passengers drop in the quiet months. Do airlines cut flights, and if not, '
                'who fills the seats?</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="d2-subtitle"><b>How the tabs build on each other:</b> ① Some regions have clear quiet months every '
        "year → ② some airlines keep flying anyway → ③ so who sits in their seats in those months? → ④ we check whether "
        "something else could explain it → ⑤ what airlines can do.</div>", unsafe_allow_html=True)
    with st.expander("About the data"):
        st.markdown(
            "- **Source:** 인천국제공항공사_항공사별 노선별 운송실적 (Public Data Portal, 2026-07-07). We downloaded the "
            "monthly CSV files and organized the data from January 2018 to December 2025 into one table (the flight "
            "counts in tab 2 also use January–June 2026).\n"
            "- **Cleaning (prepare_data2_routes.R):** kept scheduled international passenger flights only (charter and "
            "cargo flights removed), standardized airline names that changed over time, and added arrivals and departures "
            "together. Result: data/incheon_routes_monthly.csv, one row = one airline, one destination airport, one month.\n"
            "- **Local passengers:** Incheon is where their trip starts or ends (Korean or foreign, paid + free). "
            "**Transfer passengers:** Incheon is only a stop on the way: they fly in and change to another flight. They "
            "also sit on flights leaving Korea, but they are not local passengers.\n"
            "- **Flights** are recorded only from January 2025, so tabs 2 and 3 use 2025. Passenger numbers go back to "
            "2018, so tabs 1 and 4 use several years.\n"
            "- **Years left out:** 2020–2022 (COVID) and 2023 (recovery year) in tab 1; Japan 2019 too, because of the "
            "boycott of Japanese products and travel.\n"
            "- **Per day:** tab 1 uses passengers per day, so February is not low just because it is short.\n"
            "- **Airline types:** Korean LCC (Jeju Air, Jin Air, T'way, Air Premia, ...), Korean full-service (Korean Air, "
            "Asiana), Foreign airlines (all others). Tab 2 explains why we split them this way.")

    t1, t2, t3, t4, t5 = st.tabs(["1. Demand moves with the seasons", "2. Do flights follow demand?",
                                  "3. Transfer passengers fill the gap", "4. Can we trust it?",
                                  "5. Key insights"])

    # ---- Tab 1 ----
    with t1:
        d2_question("Which months are busy and which are quiet, and do they come back every year?")
        st.markdown("##### How much busier or quieter each month is than an average month")
        avg = D2["demand_avg"]
        z = np.zeros((len(D2_REGIONS), 12))
        for i, r in enumerate(D2_REGIONS):
            sub_ = avg[avg.region == r].sort_values("month")
            z[i] = 100 * (sub_["idx"].to_numpy() - 1)
        lim = float(np.max(np.abs(z)))
        text = [[("0%" if round(v) == 0 else f"{int(round(v)):+d}%") for v in row] for row in z]
        fh = go.Figure(go.Heatmap(z=z, x=MONTHS, y=D2_REGIONS, zmin=-lim, zmax=lim,
                                  colorscale=[[0, "#457B9D"], [0.5, "#FFFFFF"], [1, "#E76F51"]],
                                  text=text, texttemplate="%{text}", colorbar=dict(title="vs average<br>month", ticksuffix="%")))
        fh.update_layout(yaxis=dict(autorange="reversed"))
        show_plot(fh, height=330)
        reading(["Each cell = passengers per day in that month compared with an average month of the year. "
                 "<b>Orange = busier</b> (e.g. +17% = 17% more passengers than usual), <b>blue = quieter</b>, white = "
                 "average. Average of the normal years 2018, 2019, 2024 and 2025.",
                 "<b>Passengers here = local passengers</b>: Incheon is where their trip starts or ends (Korean or foreign). "
                 "Not everyone on a flight leaving Incheon is local: passengers who only change planes here (transfer "
                 "passengers) are not counted in this tab; they come back in tab 3."])

        st.markdown("##### Busy and quiet months at a glance")
        rows = []
        for _, d in season.iterrows():
            rows.append([d.region,
                         "None: steady all year" if d.busy == "none" else
                         f"{d.busy} (peak {MONTHS[d.peak - 1]} {100 * d.peak_pct:+.0f}%)",
                         "None: steady all year" if d.quiet == "none" else
                         f"{d.quiet} (lowest {MONTHS[d.low - 1]} {100 * d.low_pct:+.0f}%)",
                         f"{d.ratio:.2f}×"])
        html_block("shoe-caption", html_table(["Region", "Busy months (+10% or more)",
                                               "Quiet months (−10% or less)", "Busiest ÷ quietest"], rows))
        st.caption("Busy = at least 10% more passengers per day than an average month; quiet = at least 10% fewer. "
                   "Southeast Asia is the other way round: busy in the Korean winter, quiet in May.")
        jp = season[season.region == "Japan"].iloc[0]
        ne = season[season.region == "Northeast Asia"].iloc[0]
        d2_why(f"<b>Why Japan and Northeast Asia have no busy or quiet months:</b> people fly there in similar numbers "
               f"in every season. No month is even 10% above or below the average (Japan: between "
               f"{100 * jp.low_pct:+.0f}% and {100 * jp.peak_pct:+.0f}%; Northeast Asia: between "
               f"{100 * ne.low_pct:+.0f}% and {100 * ne.peak_pct:+.0f}%), so their year cannot be split into a busy "
               f"season and a quiet season. For these routes there is no 'quiet month' problem to solve.")

        st.markdown("##### How big is the season?")
        sb = season.sort_values("ratio")
        fr = go.Figure(go.Bar(x=sb.ratio, y=sb.region, orientation="h",
                              marker_color=["#E76F51" if v >= 1.4 else "#C9D3DA" for v in sb.ratio],
                              text=[f"{v:.2f}×" for v in sb.ratio], textposition="outside", cliponaxis=False,
                              textfont=dict(size=13, color="#264653")))
        fr.update_layout(xaxis=dict(title="Busiest month ÷ quietest month (passengers per day)", range=[1, 1.55],
                                    ticksuffix="×"), bargap=0.35, showlegend=False)
        show_plot(fr, height=300)
        am = season[season.region == "Americas"].iloc[0]
        eu = season[season.region == "Europe"].iloc[0]
        reading(["Passengers per day in the <b>busiest month ÷ the quietest month</b>. 1.43× = the busiest month has "
                 "43% more passengers per day than the quietest one; 1.00× = no season.",
                 f"Europe ({eu.ratio:.2f}×) and the Americas ({am.ratio:.2f}×) have the biggest season in our data: "
                 f"their gap between the busiest and quietest month is almost three times Japan's ({jp.ratio:.2f}×)."])

        st.markdown("##### Does the season come back every year?")
        d2_why("<b>Why we check this:</b> airlines can only plan for seasons that repeat. If the quiet months come at the "
               "same time every year, an airline that keeps its full schedule in those months is making a choice, not "
               "being surprised.")
        sr = season.sort_values("ratio")
        fp = go.Figure(go.Bar(x=sr.r, y=sr.region, orientation="h",
                              marker_color=["#2A9D8F" if v >= 1.25 else "#C9D3DA" for v in sr.ratio],
                              text=[f"{v:.2f}" for v in sr.r], textposition="outside", cliponaxis=False,
                              textfont=dict(size=13, color="#264653"),
                              hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
        fp.update_layout(xaxis=dict(title="Same pattern every year? (1.0 = identical)", range=[0, 1.12]),
                         bargap=0.35, showlegend=False)
        show_plot(fp, height=300)
        big = season[season.ratio >= 1.25]
        reading(["We compared the 12-month pattern of every pair of normal years (2018, 2019, 2024, 2025). "
                 "<b>1.0 = exactly the same pattern every year</b>, 0 = no relation between years.",
                 f"Yes, where there is a season: in the {len(big)} regions with clear busy and quiet months "
                 f"({', '.join(big.region)}) the pattern is almost the same every year ({big.r.min():.2f}–"
                 f"{big.r.max():.2f}). Japan ({jp.r:.2f}) and Northeast Asia ({ne.r:.2f}) are lower because they have "
                 f"almost no season to repeat: when every month is close to average, small one-off changes decide which "
                 f"month comes out a little higher."])
        d2_why(f"<b>Why we focus on the Americas next:</b> the question 'what happens to the planes in the quiet months?' "
               f"only matters where there are clear quiet months. The Americas have a big season ({am.ratio:.2f}×) that "
               f"comes back every year ({am.r:.2f}), with January–March down to {100 * am.low_pct:+.0f}%, and Korean "
               f"full-service airlines fly {100 * D2['am_fsc_flight_share']:.0f}% of the flights there.")
        learned("<b>The Americas and Europe have the biggest season in our data (busiest month about 1.4× the quietest), "
                "and it comes back every year;</b> Japan and Northeast Asia have similar demand in every season, with no "
                "real busy or quiet month. So the question 'what happens to the planes in the quiet months?' matters most "
                "on the Americas routes, and the next tabs focus there.")

    # ---- Tab 2 ----
    with t2:
        d2_question("When passengers go up and down, do airlines add and cut flights?")
        d2_why("<b>What we can and cannot see:</b> we count <b>flights</b>, not seats. An airline could also keep its "
               "flights and switch to a smaller plane in the quiet months, and that would not show here. So 'does not "
               "follow demand' below means 'does not change the number of flights'. We also only see that passengers and "
               "flights move together (or not), not which one causes the other.")
        st.markdown("##### First: why we split airlines into three types")
        st.write("Tab 1 looked at whole regions. But airlines work in different ways, so they may react to the quiet "
                 "months differently. The clearest difference in our data is how many of their passengers only change "
                 "planes at Incheon:")
        tt = D2["transfer_type"]
        ftype = go.Figure()
        for c in D2_CARRIERS:
            dc = tt[tt.carrier == c]
            ftype.add_trace(go.Bar(x=dc.region, y=100 * dc.share, name=c, marker_color=D2_CARRIER_COLORS[c],
                                   text=[f"{v:.0f}%" for v in 100 * dc.share], textposition="outside",
                                   cliponaxis=False))
        ftype.update_layout(barmode="group", xaxis=dict(categoryorder="array", categoryarray=D2_REGIONS),
                            yaxis=dict(title="Passengers who transfer at Incheon (%)"),
                            legend=dict(orientation="h", y=-0.15))
        show_plot(ftype, height=330)
        ta = D2["transfer_all"]
        am_t = tt[tt.region == "Americas"]
        reading(["Share of passengers who change planes at Incheon, 2025 (groups with 2,000+ flights).",
                 f"All routes in 2025: {100 * ta['Korean full-service']:.0f}% of passengers transfer on Korean "
                 f"full-service airlines, {100 * ta['Foreign airlines']:.0f}% on foreign airlines and only "
                 f"{100 * ta['Korean LCC']:.0f}% on Korean LCCs. On the Americas routes: "
                 + ", ".join(f"{r.carrier} {100 * r.share:.0f}%" for r in am_t.itertuples()) + ".",
                 "So from here on we compare Korean LCCs, Korean full-service airlines and foreign airlines separately. "
                 "Keep the transfer share in mind: it becomes the key in tab 3."])

        st.markdown("##### LCCs change flights with demand; full-service flights to the Americas stay flat (2025)")
        groups = st.multiselect("Select airline groups to plot:", D2_SCATTER_GROUPS,
                                default=["Korean LCC (all regions)", "Korean full-service, Americas"],
                                key="d2_scatter_groups")
        rm = D2["rm25"]
        fs = go.Figure()
        xr = [0.4, 2.5]
        fs.add_trace(go.Scatter(x=xr, y=xr, mode="lines", name="Follows fully (1.0)",
                                line=dict(color="grey", dash="dash"), hoverinfo="skip"))
        fs.add_trace(go.Scatter(x=xr, y=[1, 1], mode="lines", name="No change (0)",
                                line=dict(color="lightgrey", dash="dot"), hoverinfo="skip"))
        for g in groups:
            df = scatter_group(rm, g)
            b, a = _slope(df)
            xs = np.exp(np.linspace(np.log(df.pax_idx.min()), np.log(df.pax_idx.max()), 30))
            col = D2_GROUP_COLORS[g]
            big_ = len(df) > 500
            fs.add_trace(go.Scatter(
                x=df.pax_idx, y=df.fl_idx, mode="markers", name=g, legendgroup=g,
                marker=dict(color=col, size=5 if big_ else 8, opacity=0.25 if big_ else 0.85),
                text=[f"{ai} → {ap}, {MONTHS[m - 1]} {yy}<br>passengers {p_:.2f}, flights {f_:.2f}"
                      for ai, ap, m, yy, p_, f_ in zip(df.airline, df.airport, df.month, df.year,
                                                       df.pax_idx, df.fl_idx)],
                hoverinfo="text"))
            fs.add_trace(go.Scatter(x=xs, y=np.exp(a) * xs ** b, mode="lines", name=f"{g}: {b:.2f}",
                                    legendgroup=g, line=dict(color=col, width=4), hoverinfo="skip"))
        ticks = [0.5, 0.75, 1, 1.5, 2]
        fs.update_xaxes(type="log", range=np.log10(xr).tolist(), tickvals=ticks,
                        ticktext=["0.5", "0.75", "1", "1.5", "2"], title="Passengers (1 = the route's average month)")
        fs.update_yaxes(type="log", range=np.log10(xr).tolist(), tickvals=ticks,
                        ticktext=["0.5", "0.75", "1", "1.5", "2"], title="Flights (1 = the route's average month)")
        fs.update_layout(legend=dict(orientation="h", y=-0.18))
        show_plot(fs, height=460)
        rl = D2["resp"].get(("Americas", "Korean full-service"), float("nan"))
        rc = D2["resp"][("All regions", "Korean LCC")]
        reading(["One dot = one route in one month of 2025. Right = more passengers than the route's average month; "
                 "up = more flights.",
                 "<b>Diagonal:</b> flights follow passengers fully (response 1.0). <b>Flat line:</b> the same flights "
                 "every month (response 0). The coloured line is fitted to the dots; its slope is the supply response.",
                 f"Korean LCCs: when passengers rise 10%, flights rise about {10 * rc:.0f}% (response {rc:.2f}), so the "
                 f"dots follow the diagonal. Korean full-service to the Americas: flights rise only about {10 * rl:.0f}% "
                 f"({rl:.2f}), so the dots lie almost flat."])

        with st.expander("Is it the airline type or the region? Same region, different airline types"):
            jp_l = D2["resp"].get(("Japan", "Korean LCC"), float("nan"))
            jp_f = D2["resp"].get(("Japan", "Korean full-service"), float("nan"))
            st.markdown(f"LCCs fly mostly short routes in Asia and full-service airlines many long routes, so we "
                        f"compare them inside the same region. The gap stays (for example Japan {jp_l:.2f} vs "
                        f"{jp_f:.2f}), so it is not only a matter of region. – = fewer than 100 route-months.")
            reg_rows = []
            for r in ["Japan", "Southeast Asia", "China", "Northeast Asia", "Europe", "Americas"]:
                reg_rows.append([r] + [(f"{D2['resp'][(r, c)]:.2f}" if (r, c) in D2["resp"] else "–")
                                       for c in D2_CARRIERS])
            html_block("shoe-caption", html_table(["Region"] + D2_CARRIERS, reg_rows))
        learned("<b>Korean LCCs change their number of flights with the seasons; Korean full-service airlines to the "
                "Americas hardly do.</b> But their local passengers still fall by about 20% in the quiet months "
                "(February 2025: −22%, flights only −8%). Same flights, fewer passengers: shouldn't each flight carry far "
                "fewer passengers in January–March? Tab 3 checks.")

    # ---- Tab 3 ----
    with t3:
        d2_question("Americas routes: same flights, fewer local passengers in the quiet months. Are the planes emptier, "
                    "and if not, who fills the seats?")
        d2_why("<b>Why the Americas and January–March:</b> tab 1 showed that the Americas have the clearest quiet season, "
               "and it is always <b>January–March</b> (13–19% fewer local passengers than an average month). So this tab "
               "looks at the Americas only and compares the three airline types there.")
        st.markdown("##### Every year, January–March on the Americas routes: how big is the drop without and with transfer passengers?")
        tot_ord = ["Korean full-service", "Foreign airlines", "Korean LCC"]
        ftot = make_subplots(rows=1, cols=3, shared_yaxes=True,
                             subplot_titles=[f"<b>{c}</b>" for c in tot_ord], horizontal_spacing=0.04)
        tot_store = {}
        for i, c in enumerate(tot_ord):
            dd = _total_year(R, "Americas", c)
            tot_store[c] = dd
            show = i == 0
            ftot.add_trace(go.Bar(x=dd.year.astype(str), y=100 * dd.q_l, name="Local passengers only",
                                  legendgroup="l", showlegend=show, marker_color="#E76F51",
                                  text=[f"{v:+.0f}%" for v in 100 * dd.q_l], textposition="outside",
                                  cliponaxis=False, textfont=dict(size=10)), row=1, col=i + 1)
            ftot.add_trace(go.Bar(x=dd.year.astype(str), y=100 * dd.q_a, name="Local + transfer passengers",
                                  legendgroup="a", showlegend=show, marker_color="#2A9D8F",
                                  text=[f"{v:+.0f}%" for v in 100 * dd.q_a], textposition="outside",
                                  cliponaxis=False, textfont=dict(size=10)), row=1, col=i + 1)
        ftot.update_yaxes(range=[-48, 3], ticksuffix="%", zeroline=True, zerolinecolor="#576574")
        ftot.update_yaxes(title_text="Jan–Mar vs average month (%)", row=1, col=1)
        ftot.update_xaxes(categoryorder="array", categoryarray=[str(y) for y in D2_SHARE_YEARS])
        ftot.update_layout(barmode="group", legend=dict(orientation="h", y=-0.22), bargap=0.25)
        ftot.add_annotation(x=2, y=-18, xref="x3", yref="y3", showarrow=False,
                            text="No Korean LCC flights<br>to the Americas yet<br>(first: Air Premia, Oct 2022)",
                            font=dict(size=11, color="#576574"))
        show_plot(ftot, height=380)
        f_ = tot_store["Korean full-service"]
        o_ = tot_store["Foreign airlines"]
        l_ = tot_store["Korean LCC"]
        reading(["Passengers per day in January–March compared with that year's average month. <b>Coral</b> = local "
                 "passengers only; <b>teal</b> = local + transfer passengers. No flight counts are needed for this, so we "
                 "can use every year we have (2018, 2019, 2023, 2024, 2025; Korean LCCs only fly to the Americas from "
                 "2023). If transfer passengers fill the gap, the teal bar is much shorter than the coral one.",
                 f"Korean full-service airlines: in all {len(f_)} years transfer passengers make the January–March drop "
                 f"much smaller (on average {100 * f_.q_l.mean():+.0f}% → {100 * f_.q_a.mean():+.0f}%). Foreign airlines: "
                 f"smaller too ({100 * o_.q_l.mean():+.0f}% → {100 * o_.q_a.mean():+.0f}%). Korean LCCs (mostly Air "
                 f"Premia): no change ({100 * l_.q_l.mean():+.0f}% → {100 * l_.q_a.mean():+.0f}%), because almost none "
                 f"of their passengers transfer.",
                 "Korean LCCs first flew to the Americas in October 2022 (Air Premia), so their panel starts in 2023. "
                 "2023 was the route's first full year and its passengers were still growing (about 11,000 local "
                 "passengers in January, 25,000 in July), so part of that year's −41% is growth, not only the season."])

        st.markdown("##### Why only the Americas? The same comparison for every region (average of 2018, 2019, 2023, 2024, 2025)")
        ta_df = D2["total_all"].sort_values("removed")
        fb = go.Figure(go.Bar(
            x=100 * np.maximum(ta_df.removed, 0), y=ta_df.label, orientation="h",
            marker_color=[D2_CARRIER_COLORS[c] for c in ta_df.carrier],
            text=[f"{100 * max(v, 0):.0f}%" for v in ta_df.removed], textposition="outside", cliponaxis=False,
            hovertext=[f"{lbl}<br>swing, local only: {100 * sl:.1f}%<br>with transfers: {100 * sa:.1f}%<br>"
                       f"removed: {100 * max(v, 0):.0f}% ({yy} years)"
                       for lbl, sl, sa, v, yy in zip(ta_df.label, ta_df.sd_l, ta_df.sd_a, ta_df.removed, ta_df.years)],
            hoverinfo="text"))
        fb.update_layout(xaxis=dict(title="Share of the month-to-month swing removed by transfer passengers (%)",
                                    range=[0, 100 * max(ta_df.removed.max(), 0.01) * 1.25]),
                         yaxis=dict(title="", categoryorder="array", categoryarray=ta_df.label.tolist(),
                                    tickfont=dict(size=11)), margin=dict(l=10), bargap=0.3, showlegend=False)
        for i, c in enumerate(D2_CARRIERS):
            fb.add_annotation(x=1, xref="paper", y=0.02 + 0.06 * i, yref="paper", xanchor="right",
                              showarrow=False, text=f"<span style='color:{D2_CARRIER_COLORS[c]}'>■</span> {c}")
        show_plot(fb, height=520)
        g_ = D2["total_all"].set_index(["region", "carrier"])["removed"]
        am_fsc = g_.get(("Americas", "Korean full-service"), np.nan)
        am_for = g_.get(("Americas", "Foreign airlines"), np.nan)
        am_lcc = g_.get(("Americas", "Korean LCC"), np.nan)
        rest = D2["total_all"][D2["total_all"].region != "Americas"]
        best_rest = rest.loc[rest.removed.idxmax()]
        reading(["For each region and airline type: how much smaller the month-to-month swing in passengers per day "
                 "becomes when transfer passengers are added (5-year average, no flight counts needed). 40% = transfers "
                 "remove 40% of the swing; 0% = no help. Groups with fewer than 3 years or 300,000 passengers a year are "
                 "left out.",
                 f"Only the Americas have a real buffer: transfer passengers remove {100 * am_fsc:.0f}% of the swing for "
                 f"Korean full-service airlines and {100 * am_for:.0f}% for foreign airlines. Everywhere else it is at "
                 f"most {100 * best_rest.removed:.0f}% ({best_rest.label}), because far fewer passengers transfer there "
                 f"(tab 2). Korean LCCs to the Americas: {100 * max(0, am_lcc):.0f}%."])
        learned("<div style='font-size:1.2rem;font-weight:800;margin-bottom:6px;'>Korean full-service airlines to the "
                "Americas can keep the same flights all year because of the transfer buffer.</div>"
                "In the quiet months they lose local passengers, but transfer passengers rise at the same time. In every "
                "year from 2018 to 2025, adding transfer passengers made the January–March drop much smaller (on average "
                "−16% → −7%). Outside the Americas this buffer is small. Korean LCCs flying long-haul (mostly Air Premia) "
                "have few transfer passengers and no such buffer.")

    # ---- Tab 4 ----
    with t4:
        d2_question("Could something else explain the results?")
        st.markdown("##### Check (tab 2): the supply response computed three ways (2025)")
        ch = D2["checks"]
        short = ["Main result<br>(route by route)", "Without holiday<br>months", "All routes<br>added up"]
        fck = go.Figure()
        for g in D2_SCATTER_GROUPS:
            dg = ch[ch.group == g].set_index("check").reindex(
                ["Main result (route by route)", "Without holiday months", "All routes added up"])
            fck.add_trace(go.Scatter(
                x=short, y=dg.slope.values, mode="lines+markers+text", name=g,
                line=dict(color=D2_GROUP_COLORS[g], width=3, dash="dash" if g == "Korean full-service, Americas" else "solid"),
                marker=dict(color=D2_GROUP_COLORS[g], size=11), text=[f"{v:.2f}" for v in dg.slope.values],
                textposition="top center" if g in ("Korean LCC (all regions)", "Foreign airlines (all regions)")
                else "bottom center", textfont=dict(color=D2_GROUP_COLORS[g])))
        fck.update_layout(yaxis=dict(title="Supply response", range=[0, 1.15]), xaxis_title="",
                          legend=dict(orientation="h", y=-0.2))
        show_plot(fck, height=380)
        v_lcc = ch[(ch.group == "Korean LCC (all regions)") & (ch.check == "All routes added up")].slope.iloc[0]
        v_fsc = ch[(ch.group == "Korean full-service, Americas") & (ch.check == "All routes added up")].slope.iloc[0]
        reading(["One line per group; each dot is the supply response computed in a different way. Lines that keep "
                 "their order = the result does not depend on the method.",
                 "<b>Without holidays:</b> Lunar New Year (Jan/Feb) and Chuseok 2025 (Oct) left out. <b>All routes added "
                 "up:</b> months in which a route paused (0 flights) also count.",
                 f"Korean LCCs stay on top and full-service flights to the Americas at the bottom in all three ways. "
                 f"Adding up all routes even widens the gap (LCC {v_lcc:.2f}, full-service to the Americas {v_fsc:.2f}), "
                 f"because LCCs also pause whole routes in quiet months."])
        st.markdown("##### What we could not fix")
        lcc_am = D2["rm25"][(D2["rm25"].region == "Americas") & (D2["rm25"].carrier == "Korean LCC")]
        yp = float((lcc_am["airline_code"] == "YP").mean()) if "airline_code" in lcc_am else float("nan")
        st.markdown(
            "- We count flights, not seats: airlines could adjust with smaller planes, which we cannot see.\n"
            "- Flights are recorded only from January 2025, so the supply results in tab 2 rest on one year (2025).\n"
            f"- Korean LCCs to the Americas are mostly one airline (Air Premia, {100 * yp:.0f}% of route-months), so "
            "'LCCs have no buffer' rests on very few routes.\n"
            "- We do not know where transfer passengers come from, so we cannot say why their demand peaks in the quiet months.\n"
            "- The data has no nationality, so we only speak of local passengers (start or end their trip at Incheon), "
            "not of who they are.\n"
            "- These are patterns, not proof of cause: transfer demand may also have its own seasons.")

    # ---- Tab 5 ----
    with t5:
        d2_question("So what? What should airlines do with this?")
        st.markdown(
            f'<div class="d2-insight-headline">Korean full-service airlines keep almost the same number of flights to '
            f"the Americas all year, and their total passengers drop much less than local passengers in "
            f"January–March, every year from 2018 to 2025: transfer passengers rise when local passengers fall. "
            f"Long-haul LCCs have no such buffer.</div>", unsafe_allow_html=True)
        b1, b2, b3 = st.columns(3)
        with b1:
            st.markdown(vbox("Flights barely follow demand", f"+{10 * K2['resp_fsc_am']:.0f}%",
                             f"more flights when passengers rise 10%, Korean full-service to the Americas "
                             f"(Korean LCCs: +{10 * K2['resp_lcc']:.0f}%)"), unsafe_allow_html=True)
        with b2:
            st.markdown(vbox("Transfers shrink the swings",
                             f"{100 * K2['tot_sd_l']:.0f}% → {100 * K2['tot_sd_a']:.0f}%",
                             f"month-to-month swing in passengers, without → with transfer passengers (Korean "
                             f"full-service, Americas, {K2['tot_years']}-year average)"), unsafe_allow_html=True)
        with b3:
            st.markdown(vbox("Quiet months run on transfers",
                             f"{pct(K2['off_mean'])} vs {pct(K2['peak_mean'])}",
                             "transfer share: January–March vs September–October (5-year averages)"),
                        unsafe_allow_html=True)
        st.markdown("##### How we got here")
        st.markdown(
            "1. Tab 1: the Americas have a big season that comes back every year, so airlines know their quiet months.\n"
            "2. Tab 2: Korean LCCs cut flights in the quiet months; Korean full-service airlines to the Americas keep "
            "almost the same schedule.\n"
            "3. Tab 3: they can do this because of the transfer buffer: in every year from 2018 to 2025, when local "
            "passengers fall in January–March, transfer passengers make the drop much smaller.\n"
            "4. Tab 4: the flight result holds when measured three ways.")
        st.markdown("##### What airlines can do")
        st.markdown("<ul class='xp-findings'>"
                    "<li><b>Long-haul LCCs:</b> with no transfer passengers to fill the gap, cut flights in January–March "
                    "or find transfer partners. A new long-haul route should not start in the quiet season.</li>"
                    "<li><b>Full-service airlines:</b> sell transfer fares to fill January–March, and keep seats for local "
                    "passengers in the busy months (September–October)</li></ul>", unsafe_allow_html=True)


def scatter_group(rm, g):
    if g == "Korean full-service, Americas":
        return rm[(rm.carrier == "Korean full-service") & (rm.region == "Americas")]
    return rm[rm.carrier == D2_GROUP_CARRIER[g]]


# ==============================================================================
# UI: AI TAB (the team's texts, as in the R app)
# ==============================================================================
def ai_cell(*paras):
    return "<br><br>".join(esc(p) for p in paras)


def ai_labelled(pairs):
    return "<br><br>".join(f"<b>{esc(k)}:</b> {esc(v)}" for k, v in pairs)


def render_ai():
    st.markdown("#### Ethics Statement")
    st.info("We understand the rules on data and AI use for this project, including following the license and privacy "
            "rules of every dataset we used, understanding all of our code, and knowing that presenting AI output as our "
            "own work may be academic misconduct. We certify that we have followed all of them. Any violation is our "
            "responsibility, and we agree to receive an F in this course if we have not.")
    st.markdown("**Signed: 박선우, 송현정, 한우영, 신유진, Florian Urthaler**")

    st.markdown("#### What AI Did and What We Did")
    rows = [
        ["PCA",
         ai_cell("We came up with the analysis ideas: why only boots work well, the 5-check, one-vs-rest and same-scale "
                 "t-tests. We checked the AI output, found bugs and asked for simpler explanations. We also chose what "
                 "stays in the app and explained why sandals, shoes and slippers are hard to tell apart."),
         ai_cell("We gave AI our finished R Shiny code and the same data files, and explained which parts had to stay the "
                 "same: the 64 × 64 grayscale images, the PC scores, the five-nearest-neighbour vote with its tie-break rule, "
                 "and the saved accuracy results. When the Streamlit app was ready, we ran it ourselves and tested the same "
                 "shoes as in the R Shiny app, including the tied-vote examples (IDs 26, 43, 575 and 2), to check that the "
                 "Top 5 shoes, the predictions and the leave-one-out accuracies were the same. We also compared the "
                 "eigenshoes, the category maps and the confusion matrix graph by graph. When something was different or an "
                 "error appeared, we described the problem to AI and tested the fixed version again, until both apps gave "
                 "the same results.")],
        ["Data 1",
         ai_cell("We discussed how to build on the topic from Project 2 and how to test the hypotheses we had set up. In "
                 "Project 2 we looked at how much English had increased in Korean songs. This time we broadened the question "
                 "to whether the emotions and scenes in the songs had also come to resemble pop songs. As we ran more analyses, "
                 "the question itself shifted from 'Did K-pop get closer to pop?' to 'How did it get closer?', so we tied the "
                 "emotion analysis and the scene analysis into one storyline. We then turned the key insights into a "
                 "recommendation feature that finds K-pop songs from scene and emotion keywords or from a favorite pop song. "
                 "We designed the UI to convey not only the results but also the analysis process behind them."),
         ai_cell("We gave AI the lyrics data files and our R Shiny Data 1 tab, and listed what the Streamlit version had to "
                 "include: every analysis step, graph and table, and the song recommendation features. We then ran both apps "
                 "with the same settings and checked that the numbers, graphs and recommendations were the same. We also made "
                 "sure that the explanation texts and conclusions were the ones we had written for the R Shiny app, and asked "
                 "AI to fix any differences we found.")],
        ["Data 2",
         ai_cell("We cleaned the airport data, chose the topic and changed direction when the first idea (exit rate of new "
                 "LCC routes) failed because seasonal routes had been counted as stopped. We checked every AI result, removed "
                 "unverified claims and asked for 5 years of data instead of 1–2 years. Finally, we built the story (seasons > "
                 "flights > transfer buffer > checks), chose the Americas focus and decided what stays in the app."),
         ai_cell("We gave AI the cleaned route data and our R Shiny Data 2 tab, and explained the definitions it had to keep, "
                 "such as local and transfer passengers, passengers per day and the years left out because of COVID. After the "
                 "Streamlit app was built, we went through all five tabs and compared the key numbers with the R Shiny app: the "
                 "size of the season in each region, the supply response of each airline type and the transfer buffer on the "
                 "Americas routes. We checked that the graphs show the same patterns and that the questions, explanations and "
                 "insights are the ones we wrote, and asked AI to correct anything that did not match.")],
        ["AI",
         ai_labelled([("PCA", "AI improved the UI and built the Upload tab. It turned the team's ideas into code, ran the "
                              "tests for tabs 2–4 and suggested standardising the PCs. It also wrote the example that explains it."),
                      ("Data 1", "AI helped us find external resources to support our analysis. It also showed us results from "
                                 "several approaches to the same question, which we used as a reference when setting the direction "
                                 "of our analysis. When we reviewed the analysis as a whole, AI pointed out logical gaps and errors, "
                                 "and we recalculated from the original data to correct them. For the UI, we either refined it "
                                 "directly in R Shiny or first built several layout options in HTML, compared them, and then moved "
                                 "the chosen one into R code. AI helped us in both cases."),
                      ("Data 2", "AI turned the team's analysis ideas into code and built the charts for tabs 1–5. It ran the "
                                 "calculations (supply response, transfer buffer, 5-year checks) and suggested clearer measures, "
                                 "such as passengers per day and 'busiest ÷ quietest month'. It drafted the explanations and rewrote "
                                 "them when the team found claims that were not backed by the data.")]),
         ai_cell("AI wrote the whole Python Streamlit app from our R Shiny code. It translated the PCA (NumPy), the shoe search, "
                 "the accuracy calculations and the method comparison, rebuilt the Data 1 and Data 2 analyses with pandas, redrew "
                 "all interactive graphs with Plotly, turned the R Shiny controls into Streamlit widgets, and saved the heavy "
                 "results to files so that the app loads quickly. It also fixed the errors we reported until the results matched "
                 "the R Shiny app.")],
    ]
    html_block("shoe-caption", html_table(["Tab", "R Shiny (AI vs Team)", "Streamlit (AI vs Team)"], rows))

    st.markdown("#### Reflections")
    refl = [
        ["박선우", ai_cell("AI mainly served as a tool for directly implementing my ideas into code. It also helped guide the data "
                           "analysis process by exploring different analytical approaches and presenting visualizations of the results. "
                           "However, some of the visualizations and explanations provided by AI contained errors, and the biggest issue "
                           "was that its reasoning sometimes involved significant logical leaps. Therefore, rather than directly "
                           "incorporating AI-generated results, it was essential to double-check whether the results actually supported "
                           "the interpretations and conclusions. Through this experience, I learned that AI-generated outputs should not "
                           "be trusted without critical evaluation.")],
        ["송현정", ai_cell("In Data 2, AI helped me quickly explore the data, write the preprocessing code, compute statistics and build the "
                           "graphs. But it often over-interpreted the results. It presented a small gap as a real effect, called local "
                           "passengers 'Koreans' although the data has no nationality, and counted seasonal routes as routes that had "
                           "stopped. I found these problems by checking the numbers and graphs myself, and we tested them again with "
                           "confidence intervals and several years of data.",
                           "I also learned how much explanation matters. Because I worked on the analysis from the start, its flow felt "
                           "obvious to me. But when I looked at analyses done by other team members, their flow sometimes felt awkward and "
                           "their graphs were hard to read, and I realized my own analysis could look the same to others. So I added a "
                           "question and a reason to each tab and turned the numbers into plain words. I learned that one definition can "
                           "change a conclusion, that AI results must always be checked, and that a good analysis must be easy for others "
                           "to follow.")],
        ["한우영", ai_cell("On the PCA tab, I tried to raise our accuracy, especially for sandals, the category our app recognised worst. I "
                           "tested several ideas: changing the vote, giving each category's best PCs (found with t-tests) more weight (a "
                           "'5-check'), using only those PCs, and standardising the PCs, an idea AI suggested. Only standardising clearly "
                           "helped (74.9% → 77.0%, or 77.8% with the 5-check), and sandals stayed near 60%. The reason was that sandals are "
                           "mostly mistaken for slippers: their open straps and holes live in small PCs that the distance hardly hears, and "
                           "even at the best K about half of a sandal's detail is lost. So the limit was in the 64 × 64 grayscale images, "
                           "not in the voting rule. AI was very useful for coding and testing these ideas quickly, but it sometimes "
                           "misunderstood my requests or explained things too technically, so I had to check every result. I learned to "
                           "keep asking why a result came out that way instead of just trying another method.",
                           "Data 2 was harder. Our first idea was to use the one-year exit rate of new LCC routes to find which routes help "
                           "LCCs survive. But we forgot to separate seasonal routes, which fly only in some months, from routes that really "
                           "stopped, so our conclusions were wrong and we had to find a new direction. AI also made mistakes here. It "
                           "sometimes wrote explanations it had not checked in our data, or drew conclusions from only one or two years, and "
                           "I had to stop it and ask for proof each time. We re-analysed the data and found something we could defend: "
                           "Korean full-service airlines keep almost the same flights to the Americas all year because transfer passengers "
                           "rise when local passengers fall, and this holds in every year from 2018 to 2025. Getting there after the first "
                           "idea failed was the most rewarding part of the project. The biggest lesson was that AI is fast but not reliable "
                           "on its own: every number has to be checked against the data, and we should only show an analysis when we can "
                           "say why it matters.")],
        ["신유진", ai_cell("I relied on AI a lot for the analysis in this project. It let me run calculations quickly and compare different ways "
                           "of analyzing the same question, and it pointed out logical gaps when I tried to connect the results into one "
                           "story. But the more results piled up, the harder it became to pull them together into a single insight. I had to "
                           "accept that I couldn't use everything, and that an analysis that didn't fit the flow had to go, even when it felt "
                           "like a waste. Visualization had its own problem. Results and graphs that felt connected to me, because I had done "
                           "the analysis, looked full of logical jumps to someone seeing them for the first time. What helped most was "
                           "explaining my analysis to a teammate who hadn't worked on it and listening to their feedback, and based on that I "
                           "rebuilt almost every screen. I had packed several pieces of information into one graph to cut down the number of "
                           "graphs, but was told it was hard to follow, so I split them up again. I first showed contributions as a percentage "
                           "of the narrowed gap, but people said they had to do another calculation in their heads, so I switched everything "
                           "to a single unit that makes sense at first glance. While polishing the explanations, I even found that I had "
                           "misunderstood a measure I had created myself. Through all this, I realized how easily a graph can be read "
                           "differently from what I intended and end up passing on distorted information. There were practical mistakes too: "
                           "when linking Google Drive and Colab, I kept uploading files into a subfolder of the shared folder, so Colab "
                           "couldn't find them, and I made this mistake several times.",
                           "The biggest lesson from this project is that a visualization has to make sense to someone who knows nothing about "
                           "the analysis, and that getting there takes countless rounds of revision and thought. Good analysis means linking "
                           "one question to one graph and one conclusion so that a first-time reader can follow, rather than showing as many "
                           "results as possible. The other big lesson was about how I use AI. I used to take AI output more or less at face "
                           "value, but in this project I kept reviewing its answers until I actually understood them. Along the way I got "
                           "better at checking what a result really measures before trusting it, making sure the numbers add up, and thinking "
                           "ahead about how someone else will read a graph. If I simply follow the analysis AI suggests, it ends up driving the "
                           "work, and I get plenty of results but no story. I need to set the questions and the direction myself, and use AI "
                           "as a tool to calculate and check along the way.")],
        ["Florian Urthaler", ai_cell("Compared to Project 2, I used AI to deepen our PCA analysis—exploring how individual PCs separate shoe "
                                     "categories, testing weighted distance methods, and building clearer visuals to explain how and why PCA "
                                     "works. AI also helped me port the R Shiny app to Streamlit and manage our Git repository. While it "
                                     "occasionally overcomplicated layouts or missed R-to-Python library differences, refining its output gave "
                                     "me a much clearer grasp of what separates strong, question-driven analysis from superficial results while "
                                     "keeping our team's scope focused.")],
    ]
    html_block("shoe-caption", html_table(["Member", "Reflection"], refl))

    st.markdown("#### Contributions")
    contrib = [
        ["박선우", ai_cell("I was primarily responsible for the emotion analysis section of the Data1 tab. I used external resources to extract "
                           "emotion-related keywords and created the emotion dataset through a process of refinement and adjustment. I then "
                           "analyzed this data to identify key insights related to emotions. I was also responsible for implementing the song "
                           "recommendation feature, which recommends songs when users choose a Billboard song. Additionally, I participated in "
                           "discussions about revisions to the PCA section.")],
        ["송현정", ai_cell("I restructured the PCA tab into an insight-driven flow (question > answer > graphs > what we learned) and analyzed why "
                           "only boots were classified well, using score maps, difference images, t-statistics and a confusion matrix. I compared "
                           "ways to improve classification by leave-one-out accuracy, added the photo upload tab and cached the results to speed "
                           "up the app. In Data 2, I designed the research question and the flow of tabs 1–5, wrote the preprocessing script, and "
                           "built the supply-response scatter plot (tab 2), checked the results three ways (tab 4) and wrote the key insight with "
                           "actions for airlines (tab 5). Finally, I merged the code of each tab (PCA, Data 1 and Data 2) into one app and gave all "
                           "tabs the same layout and design.")],
        ["한우영", ai_cell("Worked with 송현정 on the PCA tab: developed the analysis further, filled in parts where the explanations were missing, "
                           "changed the UI and looked for insights. In Data 2, built the story and the presentation flow with 송현정 from the data "
                           "we collected together, then found the visualisations that best explain each of our tabs and organised the content.")],
        ["신유진", ai_cell("I collected the Data 1 lyrics, extending the Melon year-end chart lyrics from 11 to 20 years through web crawling and newly "
                           "collecting 20 years of Billboard lyrics. I was responsible for the scene analysis: I found the scenes in lyrics with an "
                           "NMF topic model, designed an analysis that splits how much closer K-pop's emotions got to pop songs into four factors, "
                           "checked the results in several ways, and drew the scene-side insights. I also designed how recommendation feature 1 "
                           "picks songs, and designed and built its screen layout myself so it works like a real service. In the app, I built the "
                           "scene analysis pages and added navigation such as a subtopic menu and appendix buttons. Throughout the project, I kept "
                           "revising my analysis, explanations and graphs based on my teammates' feedback until they could be understood at a glance.")],
        ["Florian Urthaler", ai_cell("Expanded the PCA tab (category-separability visuals and classification tests), ported the R Shiny app to "
                                     "Streamlit, managed the Git repository, and helped keep the team's analytical scope aligned.")],
    ]
    html_block("shoe-caption", html_table(["Member", "Contribution"], contrib))


# ==============================================================================
# MAIN
# ==============================================================================
def main():
    st.markdown(CSS, unsafe_allow_html=True)
    st.title("🐿️ Chipmunk")

    P = None
    if CATALOGUE_CSV.exists() and (CATALOGUE_DIR).exists():
        P = load_pca()
    if P is not None:
        st.session_state.setdefault("cat_id", int(P["ids"][0]))
        st.session_state.setdefault("K", min(20, P["k_max"]))
        best_k = P["best_k"]
        with st.sidebar:
            st.header("PCA Controls")
            st.number_input(f"Catalogue ID ({P['ids'].min()}–{P['ids'].max()})",
                            min_value=int(P["ids"].min()), max_value=int(P["ids"].max()),
                            step=1, key="cat_id")
            st.slider("Number of Principal Components (K)", min_value=1, max_value=P["k_max"],
                      step=1, key="K")
            st.button(f"Use best K (K = {best_k})", type="primary", on_click=set_k, args=(best_k,))
            st.caption("Best K = the K with the highest leave-one-out accuracy (Explain PCA → tab 3).")
            st.divider()
            st.markdown("**Try a tied vote**")
            st.caption("At K = 20, these shoes get a 2 : 2 : 1 vote. Click one to load it (K is set to 20) and see "
                       "how the tie is broken under the Top 5 table.")
            cols = st.columns(4)
            for i, tid in enumerate([26, 43, 575, 2]):
                cols[i].button(f"ID {tid}", key=f"tie_{tid}", on_click=load_tie, args=(tid,))
            st.caption("ID 575 and ID 2: the nearest shoe's category loses because it has only 1 vote "
                       "(ID 2 ends up wrong).")
    else:
        st.warning("Shoe catalogue not found (data/shoes_meta.csv and data/shoes/*.png). The PCA tab is skipped.")

    tab_pca, tab_d1, tab_d2, tab_ai = st.tabs(["PCA", "Data 1", "Data 2", "AI"])
    with tab_pca:
        if P is None:
            st.info("No shoe catalogue found.")
        else:
            render_pca(P, int(st.session_state["K"]), int(st.session_state["cat_id"]))
    with tab_d1:
        render_data1(load_d1())
    with tab_d2:
        if ROUTES_FILE.exists():
            render_data2(load_routes())
        else:
            st.warning("Data 2 file not found: data/incheon_routes_monthly.csv")
    with tab_ai:
        render_ai()


if __name__ == "__main__":
    main()
