"""Report figures for task 2.8, made only from the dataset and the saved predictions/metrics
(no training, no retrieval rerun).

Run:  OMP_NUM_THREADS=4 python -I make_figures.py      (called at the end of run.sh)

Writes into figures/:
  source_examples.png          8 raw STEM inputs (train split) spanning lattice types / chemistries
  source_image_structure.png   4 inputs next to their true structure (top view, unit cell, atoms by element)
  source_dataset_summary.png   split sizes per lattice class, lattice-a histogram, atoms/cell, common elements
  model_schematic.png          pipeline of the final method with the settings used in main.py / results.json
  model_examples.png           test image | true structure | predicted structure, successes and failures
  model_parity_abc.png         predicted vs true a, b, c for our model and both baselines
  model_match_by_class.png     StructureMatcher.fit match rate per lattice class and per atoms-per-cell (+ ablation)
  model_thickness_rmsd.png     layer-thickness error vs RMSD for matched test samples
  lattice_and_accuracy.png     residual of a and accuracy bars for all four methods (moved here from main.py)
  retrieved_templates.png      every 50th test image with the templates of ours and of the ablation (moved from main.py)
  source_fft_scale.png         FFT fringe period vs true a (pixel size is not fixed)
Needs the per-sample metric csvs written by main.py (StructureMatcher.fit criterion).
"""
import io
import os
import sys
import json
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import pandas as pd
import yaml
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon

from common import DATA, parse_answer, parse_formula, rec_to_structure, _SM, Composition, Element, Lattice, Structure

FIG = os.path.join(HERE, "figures")
PRED = os.path.join(HERE, "predictions")
DPI = 120
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "savefig.bbox": "tight", "savefig.pad_inches": 0.1})

# colours for methods (consistent across figures)
C_OURS, C_B1, C_B2, C_ABL = "#1f5fa8", "#d9822b", "#5a9a3c", "#8e6bb8"

with open(os.path.join(HERE, "_pkgs", "pymatgen", "vis", "ElementColorSchemes.yaml")) as fh:
    JMOL = {k: np.array(v) / 255 for k, v in yaml.safe_load(fh)["Jmol"].items()}


# ----------------------------------------------------------------------------- data helpers
def load_meta(split):
    df = pd.read_parquet(f"{DATA}/{split}-00000-of-00001.parquet", columns=["id", "question", "answer"])
    recs = [parse_answer(a) for a in df["answer"]]
    forms = [parse_formula(q) for q in df["question"]]
    return df.id.tolist(), recs, forms


def load_images(split, rows):
    """Decode only the requested rows (keeps memory small)."""
    df = pd.read_parquet(f"{DATA}/{split}-00000-of-00001.parquet", columns=["image"])
    return {i: np.array(Image.open(io.BytesIO(df.image.iloc[i]["bytes"])).convert("L")) for i in rows}


def lattice_class(r):
    a, b = r["abc"][:2]
    g = r["angles"][2]
    if abs(g - 120) < 0.5 or abs(g - 60) < 0.5:
        return "hexagonal"
    if abs(g - 90) < 0.5:
        return "square" if abs(a - b) < 1e-3 else "rectangular"
    return "distorted hex"  # gamma 115-119 deg (mostly 119) or 59 deg


CLASSES = ["hexagonal", "distorted hex", "square", "rectangular"]
CLASS_TICKS = ["hexagonal\n(γ=120/60°)", "distorted hex\n(γ≈115–119°)", "square", "rectangular"]


def short_id(i):
    return i.split("-")[1].split("_")[0][:8]


def rec_from_poscar(s):
    st = Structure.from_str(s.replace("\\n", "\n"), fmt="poscar")
    return dict(abc=np.array(st.lattice.abc), angles=np.array(st.lattice.angles),
                species=[sp.symbol for sp in st.species], frac=st.frac_coords)


def read_zip_csv(name):
    with zipfile.ZipFile(os.path.join(PRED, name + ".csv.zip")) as zf:
        return pd.read_csv(zf.open(name + ".csv"))


def savefig(fig, name):
    path = os.path.join(FIG, name)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    if os.path.getsize(path) > 450 * 1024:  # noisy STEM images compress badly: 256-colour palette keeps it < 600 KB
        im = Image.open(path).convert("RGB")
        arr = np.asarray(im).astype(int)
        if np.abs(arr - arr.mean(2, keepdims=True)).max() <= 2:
            im = im.convert("L")  # grey-only figure: lossless enough as 8-bit greyscale
        else:
            im = im.quantize(256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
        im.save(path, optimize=True)
    print(f"wrote {path} ({os.path.getsize(path) / 1024:.0f} KB)", flush=True)


# ----------------------------------------------------------------------------- structure drawing
def element_colors(els):
    """Jmol colours, unless two of the elements look alike (or are both near-white): then a categorical palette."""
    els = list(dict.fromkeys(els))
    cols = {e: JMOL.get(e, np.array([0.6, 0.6, 0.6])) for e in els}
    clash = any(np.linalg.norm(cols[a] - cols[b]) < 0.35 for i, a in enumerate(els) for b in els[i + 1:])
    clash |= sum(cols[e].mean() > 0.8 for e in els) > 1
    if clash:
        pal = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf"]
        cols = {e: pal[k % len(pal)] for k, e in enumerate(sorted(els, key=lambda x: Element(x).Z))}
    return cols


def _rad(e):
    return float(np.clip(0.33 * (Element(e).atomic_radius or 1.2), 0.22, 0.62))


def _legend(ax, els, cols, extra=None):
    h = [plt.Line2D([], [], marker="o", ls="", mfc=cols[e], mec="k", ms=7, label=e) for e in els]
    if extra:
        h += extra
    ax.legend(handles=h, loc="upper left", fontsize=7, ncol=len(h), frameon=True, framealpha=0.85,
              handletextpad=0.1, columnspacing=0.6, borderpad=0.3)


def draw_structure(ax, r, title=None, n=2, lims=None, cols=None, marks=()):
    """Top view (projection along c) of an n x n supercell; the origin unit cell is outlined bold.
    Atoms are coloured by element (Jmol colours unless they clash), drawn from bottom to top layer.
    marks: indices of atoms (in r) to ring in red."""
    cols = cols or element_colors(r["species"])
    M = Lattice.from_parameters(*r["abc"], *r["angles"]).matrix
    va, vb = M[0, :2], M[1, :2]
    fr = np.mod(np.asarray(r["frac"]), 1.0)
    atoms = []
    for i in range(n):
        for j in range(n):
            for k, (e, f) in enumerate(zip(r["species"], fr)):
                xy = (f[0] + i) * va + (f[1] + j) * vb
                atoms.append((f[2] * r["abc"][2], xy, e, k in marks))
    atoms.sort(key=lambda t: t[0])
    for z, xy, e, mk in atoms:
        ax.add_patch(Circle(xy, _rad(e), fc=cols[e], ec="k", lw=0.5, zorder=3))
        if mk:
            ax.add_patch(Circle(xy, _rad(e) + 0.18, fc="none", ec="red", lw=1.8, zorder=5))
    o = np.zeros(2)
    ax.add_patch(Polygon([o, n * va, n * va + n * vb, n * vb], closed=True, fill=False, ls=":", lw=0.8, ec="0.5", zorder=1))
    ax.add_patch(Polygon([o, va, va + vb, vb], closed=True, fill=False, lw=1.6, ec="k", zorder=4))
    ax.set_aspect("equal")
    if lims is None:
        corners = np.array([o, n * va, n * vb, n * va + n * vb])
        lims = (corners.min(0) - 0.8, corners.max(0) + 0.8)
    ax.set_xlim(lims[0][0], lims[1][0]); ax.set_ylim(lims[0][1], lims[1][1])
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("0.8")
    if title:
        ax.set_title(title, fontsize=9)
    extra = [plt.Line2D([], [], marker="o", ls="", mfc="none", mec="red", mew=1.8, ms=9, label="wrong species")] if len(marks) else None
    _legend(ax, list(dict.fromkeys(r["species"])), cols, extra)
    return lims


def side_coords(r, n=2):
    """Cartesian (x along a, z) of an n-cell row along a, z centred on the layer mid-plane."""
    M = Lattice.from_parameters(*r["abc"], *r["angles"]).matrix
    fr = np.asarray(r["frac"]).copy()
    z = fr[:, 2] * r["abc"][2]
    z = z - (z.max() + z.min()) / 2
    out = []
    for i in range(n):
        for j in range(n):
            for e, f, zz in zip(r["species"], fr, z):
                x = (np.mod(f[0], 1) + i) * M[0, 0] + (np.mod(f[1], 1) + j) * M[1, 0]
                out.append((x, zz, e, j))
    return out


def layer_thickness(r):
    z = np.asarray(r["frac"])[:, 2] * r["abc"][2]
    return float(z.max() - z.min())


def draw_side(ax, r, title=None, cols=None, xlim=None, zlim=2.6):
    """Side view (projection along b): x along a, vertical = z (Angstrom); thickness = z-extent of the layer."""
    cols = cols or element_colors(r["species"])
    pts = sorted(side_coords(r), key=lambda t: -t[3])  # back rows first
    for x, z, e, j in pts:
        ax.add_patch(Circle((x, z), _rad(e), fc=cols[e], ec="k", lw=0.5, zorder=3, alpha=1.0 if j == 0 else 0.55))
    t = layer_thickness(r)
    for zz in (-t / 2, t / 2):
        ax.axhline(zz, color="0.5", lw=0.7, ls=":")
    ax.set_aspect("equal")
    xs = [p[0] for p in pts]
    ax.set_xlim(*(xlim or (min(xs) - 0.8, max(xs) + 0.8))); ax.set_ylim(-zlim, zlim)
    ax.set_xticks([]); ax.tick_params(labelsize=7)
    ax.set_ylabel("z (Å)", fontsize=8)
    ax.text(0.98, 0.03, f"thickness {t:.2f} Å", transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
            bbox=dict(fc="white", ec="0.7", boxstyle="round,pad=0.2"))
    if title:
        ax.set_title(title, fontsize=9)


def wrong_species_sites(p, t):
    """Indices of predicted atoms whose species differs from the nearest true site, after the origin shift that
    best superimposes the two atom sets (species ignored). Only meaningful for equal atom counts."""
    if len(p["species"]) != len(t["species"]):
        return []
    M = Lattice.from_parameters(*p["abc"], *p["angles"]).matrix
    fp, ft = np.asarray(p["frac"]), np.asarray(t["frac"])
    best = (np.inf, None)
    for i in range(len(fp)):
        for j in range(len(ft)):
            sh = ft[j] - fp[i]
            d = fp[:, None, :] + sh - ft[None, :, :]
            d -= np.round(d)
            D = np.linalg.norm(d @ M, axis=-1)
            nn = D.argmin(1)
            cost = D[np.arange(len(fp)), nn].sum()
            if cost < best[0]:
                best = (cost, nn)
    nn = best[1]
    return [k for k in range(len(fp)) if p["species"][k] != t["species"][nn[k]]]


def struct_extent(r, n=2):
    M = Lattice.from_parameters(*r["abc"], *r["angles"]).matrix
    va, vb = M[0, :2], M[1, :2]
    c = np.array([[0, 0], n * va, n * vb, n * va + n * vb])
    return c.min(0) - 0.8, c.max(0) + 0.8


def union_lims(l1, l2):
    lo = np.minimum(l1[0], l2[0]); hi = np.maximum(l1[1], l2[1])
    # equal span in x and y so both panels share one scale
    span = (hi - lo).max()
    mid = (hi + lo) / 2
    return mid - span / 2 - 0.6, mid + span / 2 + 0.6  # small extra headroom for the legend


def show_img(ax, img, title=None):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    ax.set_xticks([]); ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)


def img_title(id_, form, r):
    a, b, c = r["abc"]; g = r["angles"][2]
    return f"{form}  ({short_id(id_)})\na={a:.2f} b={b:.2f} c={c:.1f} Å, γ={g:.0f}°\n{len(r['species'])} atoms/cell, {lattice_class(r)}"


# ----------------------------------------------------------------------------- source figures
def pick_examples(recs, forms, rng):
    crit = [
        lambda r, f: lattice_class(r) == "hexagonal" and len(r["species"]) == 3 and len(set(r["species"])) == 2,
        lambda r, f: lattice_class(r) == "hexagonal" and len(set(r["species"])) == 3 and len(r["species"]) == 3,
        lambda r, f: lattice_class(r) == "rectangular" and len(r["species"]) == 6,
        lambda r, f: lattice_class(r) == "square",
        lambda r, f: lattice_class(r) == "hexagonal" and len(r["species"]) >= 8,
        lambda r, f: lattice_class(r) == "distorted hex",
        lambda r, f: lattice_class(r) == "rectangular" and len(r["species"]) >= 10,
        lambda r, f: len(set(r["species"])) >= 4,
    ]
    order = rng.permutation(len(recs))
    out = []
    for c in crit:
        for i in order:
            if i not in out and c(recs[i], forms[i]):
                out.append(int(i)); break
    return out


def fig_source(ids_tr, R_tr, F_tr, ids_te, R_te, F_te):
    sel = pick_examples(R_tr, F_tr, np.random.RandomState(3))
    imgs = load_images("train", sel)

    fig, axs = plt.subplots(2, 4, figsize=(11.5, 7.2))
    for ax, i in zip(axs.ravel(), sel):
        show_img(ax, imgs[i], img_title(ids_tr[i], F_tr[i], R_tr[i]))
    fig.suptitle("Raw inputs: simulated 256×256 STEM images of C2DB monolayers (train split)", fontsize=11)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.86, wspace=0.05, hspace=0.36)
    savefig(fig, "source_examples.png")

    pairs = sel[:4]
    fig, axs = plt.subplots(2, 4, figsize=(13, 7.0), gridspec_kw=dict(wspace=0.08, hspace=0.25))
    for k, i in enumerate(pairs):
        ax_i, ax_s = axs[k // 2, 2 * (k % 2)], axs[k // 2, 2 * (k % 2) + 1]
        show_img(ax_i, imgs[i], f"{F_tr[i]} ({short_id(ids_tr[i])}): STEM image")
        draw_structure(ax_s, R_tr[i], f"true structure, top view (2×2 cells)\na={R_tr[i]['abc'][0]:.2f} Å, "
                                      f"b={R_tr[i]['abc'][1]:.2f} Å, γ={R_tr[i]['angles'][2]:.0f}°")
    fig.suptitle("Input image and target structure (bold: unit cell; atoms in Jmol element colours, upper layer drawn on top)",
                 fontsize=11)
    savefig(fig, "source_image_structure.png")

    # dataset summary
    fig, axs = plt.subplots(1, 4, figsize=(16, 4.0))
    cnt = pd.DataFrame({"train": pd.Series([lattice_class(r) for r in R_tr]).value_counts(),
                        "test": pd.Series([lattice_class(r) for r in R_te]).value_counts()}).reindex(CLASSES).fillna(0)
    x = np.arange(len(CLASSES))
    for k, (col, c) in enumerate([("train", C_OURS), ("test", C_B1)]):
        b = axs[0].bar(x + (k - 0.5) * 0.38, cnt[col], 0.38, color=c, label=f"{col} (n={len(R_tr) if col == 'train' else len(R_te)})")
        axs[0].bar_label(b, fmt="%d", fontsize=8)
    axs[0].set_xticks(x); axs[0].set_xticklabels(CLASS_TICKS, fontsize=8); axs[0].set_ylabel("images")
    axs[0].set_title("2D lattice class per split"); axs[0].legend(fontsize=8)
    axs[0].set_ylim(0, cnt.values.max() * 1.15)

    a_tr = np.array([r["abc"][0] for r in R_tr]); a_te = np.array([r["abc"][0] for r in R_te])
    bins = np.linspace(2, 11, 37)
    axs[1].hist(a_tr, bins, color=C_OURS, alpha=0.75, density=True, label="train")
    axs[1].hist(a_te, bins, histtype="step", color=C_B1, lw=2, density=True, label="test")
    axs[1].set_xlabel("lattice a (Å)"); axs[1].set_ylabel("density"); axs[1].set_title("Lattice constant a"); axs[1].legend(fontsize=8)

    n_tr = pd.Series([len(r["species"]) for r in R_tr]).value_counts().sort_index()
    n_te = pd.Series([len(r["species"]) for r in R_te]).value_counts().sort_index()
    ns = sorted(set(n_tr.index) | set(n_te.index))
    xs = np.arange(len(ns))
    axs[2].bar(xs - 0.2, n_tr.reindex(ns).fillna(0) / len(R_tr), 0.4, color=C_OURS, label="train")
    axs[2].bar(xs + 0.2, n_te.reindex(ns).fillna(0) / len(R_te), 0.4, color=C_B1, label="test")
    axs[2].set_xticks(xs); axs[2].set_xticklabels(ns, fontsize=8)
    axs[2].set_xlabel("atoms per unit cell"); axs[2].set_ylabel("fraction of images"); axs[2].set_title("Atoms per cell")
    axs[2].legend(fontsize=8)

    el = pd.Series([e for r in R_tr for e in set(r["species"])]).value_counts().head(20)
    axs[3].barh(np.arange(len(el))[::-1], el.values / len(R_tr), color=[JMOL.get(e, (.6, .6, .6)) for e in el.index], ec="k", lw=0.5)
    axs[3].set_yticks(np.arange(len(el))[::-1]); axs[3].set_yticklabels(el.index, fontsize=8)
    axs[3].set_xlabel("fraction of train structures containing element"); axs[3].set_title("20 most common elements (train)")
    fig.tight_layout()
    savefig(fig, "source_dataset_summary.png")


# ----------------------------------------------------------------------------- model schematic
def fig_schematic():
    res = json.load(open(os.path.join(HERE, "results.json")))
    W = res["retrieval_weights"]
    fig, ax = plt.subplots(figsize=(15, 8.2))
    ax.set_xlim(0, 15); ax.set_ylim(0, 8.2); ax.axis("off")

    def box(x, y, w, h, title, body, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec="0.25", lw=1.2))
        ax.text(x + w / 2, y + h - 0.12, title, ha="center", va="top", fontsize=10.5, weight="bold")
        ax.text(x + 0.12, y + h - 0.48, body, ha="left", va="top", fontsize=8.6, linespacing=1.35)
        return (x, y, w, h)

    def arrow(p, q, text=None, rad=0.0, toff=(0, 0.12)):
        ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", lw=1.6, color="0.2",
                                                        connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))
        if text:
            m = ((p[0] + q[0]) / 2 + toff[0], (p[1] + q[1]) / 2 + toff[1])
            ax.text(*m, text, ha="center", va="bottom", fontsize=8, style="italic", color="0.25")

    IN, NN, RET, OUT = "#e8eef7", "#fdf0dc", "#e5f2e0", "#f3e6f3"
    b_img = box(0.2, 5.6, 2.7, 2.3, "Input 1: STEM image", "256×256 grey image\n(per-image standardised)\nno pixel-size information", IN)
    b_frm = box(0.2, 2.2, 2.7, 2.3, "Input 2: formula", "reduced formula from the\nquestion text, e.g. 'MoS2'\n(sample id is NOT used)", IN)
    b_cnn = box(3.5, 5.6, 3.3, 2.3, "ResNet-34 (timm)", "ImageNet-pretrained, 1-ch input\nglobal-avg-pooled features (512)\nTTA: mean over 4 flips\n→ also L2-normalised as\n    image embedding", NN)
    b_cmp = box(3.5, 2.2, 3.3, 2.3, "Composition descriptor", "element fractions (100-d)\n+ weighted / max / min of\n  Z, χ, radius, row, group, mass\n+ #atoms, #elements\n→ MLP (→128)", NN)
    b_trk = box(7.4, 3.6, 2.8, 2.9, "Trunk MLP + heads", "concat(512+128) → 512 → 256\nheads:\n• a, b, c (regression)\n• γ class: 90/120/119/60/other\n• Z multiplier: 1 / 2 / 4\nloss: smooth-L1 + 0.3·CE + 0.3·CE", NN)
    b_ret = box(11.2, 5.2, 3.6, 2.85, "Template retrieval", "candidates: train structures with\nthe same anonymous stoichiometry\n(AB2, ABC, ...); minimise\n"
                f"  {W['lattice']:g}·|log lattice ratio|\n  + {W['gamma']:g}·(−log p_γ) + {W['Z']:g}·(−log p_Z)\n"
                f"  + {W['embedding']:g}·(1 − cos emb)\n  + {W['chem']:g}·chem. dissimilarity", RET)
    b_sub = box(11.2, 1.95, 3.6, 2.85, "Substitution + assembly", "map template → query elements\n(electronegativity rank within\nequal-count groups)\nfrac. coords, γ: from template\n"
                "a, b: CNN (averaged if a=b)\nc: CNN, layer thickness kept\n" f"   (c_mode = '{W['c_mode']}')", RET)
    b_out = box(7.4, 0.25, 3.2, 1.65, "Predicted structure", "lattice + species + frac. coords\n→ POSCAR in AtomGen csv.zip", OUT)
    b_scr = box(3.5, 0.25, 3.3, 1.65, "Scoring (test split only)", "pymatgen StructureMatcher.fit\n(ltol 0.2, stol 0.3, angle_tol 5),\nMAE a/b/c/γ, strict match, RMSD", OUT)

    arrow((2.9, 6.75), (3.5, 6.75))
    arrow((2.9, 3.35), (3.5, 3.35))
    arrow((6.8, 6.1), (7.4, 5.7))
    arrow((6.8, 3.35), (7.4, 4.2))
    arrow((6.8, 7.4), (11.2, 7.4), "image embedding (512-d)", toff=(0, 0.08))
    arrow((10.2, 6.1), (11.2, 6.1), "p_γ, p_Z,\nCNN a, b", toff=(0, 0.06))
    arrow((13.0, 5.2), (13.0, 4.8), None)
    ax.text(13.1, 4.98, "best template", fontsize=8, style="italic", color="0.25", va="center")
    arrow((10.2, 4.2), (11.2, 4.2), "CNN\na, b, c", toff=(0, 0.06))
    arrow((12.2, 1.95), (10.6, 1.1))
    arrow((7.4, 1.1), (6.8, 1.1))
    # formula also defines the candidate set and the substitution target
    ax.plot([1.55, 1.55, 11.0], [2.2, 2.07, 2.07], color="0.45", lw=1.2, ls="--")
    ax.annotate("", xy=(11.2, 2.07), xytext=(10.9, 2.07), arrowprops=dict(arrowstyle="-|>", lw=1.2, color="0.45"))
    ax.text(7.45, 2.1, "formula → candidate set + substitution target", fontsize=8, style="italic", color="0.35", va="bottom")

    ax.text(0.2, 0.95, "Training (train split only):\n40 epochs, AdamW + OneCycle\n(lr 3e-4 CNN / 1e-3 heads),\nbs 64, bf16; aug: flips,\ncontrast, noise.\n"
            "Retrieval weights + c_mode\nchosen on a 15% train hold-out.", fontsize=8, va="center", ha="left", color="0.2",
            bbox=dict(boxstyle="round", fc="white", ec="0.6"))
    ax.set_title("Final method: CNN (image + formula) → template retrieval → element substitution → structure", fontsize=12, weight="bold")
    savefig(fig, "model_schematic.png")


# ----------------------------------------------------------------------------- model behaviour
METHODS = [  # (label, results.json key, per-sample csv, submission key, colour)
    ("CNN + retrieval (ours)", "model_cnn_retrieval_substitution", "per_sample_metrics_model.csv", "cnn_retrieval", C_OURS),
    ("Baseline 1: formula prior", "baseline1_formula_prior", "per_sample_metrics_baseline1_prior.csv", "baseline1_prior", C_B1),
    ("Baseline 2: FFT-NN", "baseline2_fft_nn", "per_sample_metrics_baseline2_fftnn.csv", "baseline2_fftnn", C_B2),
    ("Ablation: lattice-only retrieval", "ablation_lattice_only_retrieval", "per_sample_metrics_ablation_lattice_only.csv", None, C_ABL),
]


def match_label(m):
    """Row label from the per-sample metrics (StructureMatcher.fit criterion)."""
    if m.sm_match:
        side = "below" if m.sm_rms_A < 0.1 else "above"
        return f"matched, RMSD {m.sm_rms_A:.2f} Å ({side} 0.1 Å target)"
    if m.n_pred != m.n_true:
        return f"no match: {m.n_pred} vs {m.n_true} atoms (wrong prototype)"
    return "no match: same atom count, wrong arrangement"


def fig_accuracy():
    """Replaces the old main.py figure: residual of a (left) and test-split accuracy bars for all four methods."""
    res = json.load(open(os.path.join(HERE, "results.json")))["test"]
    per = pd.read_csv(os.path.join(PRED, "per_sample_metrics_model.csv"))
    d = read_zip_csv("AI-AtomGen-cnn_retrieval_a-c2db_stem-test-mae")
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.9), gridspec_kw=dict(width_ratios=[2, 5]))
    r = d.prediction - d.target
    ax = axs[0]
    ax.axhline(0, color="k", lw=0.8)
    ax.scatter(d.target, r, s=9, alpha=0.6, color=C_OURS, lw=0)
    ax.axhline(r.mean(), color=C_OURS, ls="--", lw=1)
    ax.text(0.03, 0.04, f"mean signed error {r.mean():+.3f} Å\nMAE {r.abs().mean():.3f} Å", transform=ax.transAxes, fontsize=8.5,
            bbox=dict(fc="white", ec="0.7", boxstyle="round,pad=0.2"))
    ax.set_xlabel("true a (Å)"); ax.set_ylabel("predicted − true a (Å)")
    ax.set_title("Residual of a, final structure\n(CNN a, b; symmetrised when template has a = b)", fontsize=9.5)
    ax.grid(alpha=0.25)

    keys = [("composition_exact_acc", "composition\nexact"), ("lattice_within_5pct", "lattice\nwithin 5%"),
            ("strict_match_rate", "strict\nmatch"), ("structurematcher_match_rate", "StructureMatcher\nmatch (fit)"),
            ("frac_matched_and_rmsd_below_0.1A", "matched and\nRMSD < 0.1 Å")]
    ax = axs[1]
    x = np.arange(len(keys))
    w = 0.2
    for k, (lab, key, _, _, c) in enumerate(METHODS):
        v = [res[key][kk] or 0.0 for kk, _ in keys]
        b = ax.bar(x + (k - 1.5) * w, v, w, color=c, label=lab)
        ax.bar_label(b, labels=[f"{y:.2f}" if y > 0 else "0" for y in v], fontsize=7, padding=1)
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in keys], fontsize=9)
    ax.set_ylim(0, 1.1); ax.set_ylabel("fraction of test images"); ax.grid(axis="y", alpha=0.25)
    ax.set_title("Test-split accuracy (352 images)", fontsize=10)
    ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=False)
    fig.tight_layout()
    savefig(fig, "lattice_and_accuracy.png")


def fig_templates(ids_tr, R_tr, F_tr, ids_te, R_te, F_te):
    """Replaces the old main.py figure: every 50th test image (j = 0, 50, ..., 250), the template our retrieval chose
    and the template the lattice-only ablation chose, with the StructureMatcher.fit outcome."""
    per = pd.read_csv(os.path.join(PRED, "per_sample_metrics_model.csv"))
    abl = pd.read_csv(os.path.join(PRED, "per_sample_metrics_ablation_lattice_only.csv"))
    sub = read_zip_csv("AI-AtomGen-cnn_retrieval-c2db_stem-test-rmse")
    pos = {i: k for k, i in enumerate(ids_tr)}
    sel = [k * 50 for k in range(6)]
    tsel = sorted({pos[per.template_train_id[j]] for j in sel} | {pos[abl.template_train_id[j]] for j in sel})
    im_te, im_tr = load_images("test", sel), load_images("train", tsel)

    def mapping(tid, pred):
        t = R_tr[pos[tid]]["species"]
        mp = dict(zip(t, pred["species"]))
        ch = [f"{a}→{b}" for a, b in mp.items() if a != b]
        return ", ".join(ch) if ch else "same elements"

    def res_txt(m):
        return f"match, RMSD {m.sm_rms_A:.2f} Å" if m.sm_match else "no match"

    fig, axs = plt.subplots(3, 6, figsize=(15, 9.4))
    for k, j in enumerate(sel):
        show_img(axs[0, k], im_te[j], f"test: {F_te[j]} ({short_id(ids_te[j])})")
        p = rec_from_poscar(sub.prediction[j])
        for row, (tab, lab) in enumerate([(per, "ours"), (abl, "ablation")], start=1):
            tid = tab.template_train_id[j]
            m = tab.loc[j]
            show_img(axs[row, k], im_tr[pos[tid]],
                     f"{lab}: {F_tr[pos[tid]]}\n" + (f"({mapping(tid, p)})\n" if row == 1 else "") + res_txt(m))
            axs[row, k].title.set_color("#1b7a1b" if m.sm_match else "#b02020")
    for row, lab in enumerate(["test image", "template, ours", "template, ablation\n(lattice-only)"]):
        axs[row, 0].set_ylabel(lab, fontsize=10)
    fig.suptitle("Retrieved training templates for every 50th test image (StructureMatcher.fit outcome of the final structure)",
                 fontsize=11)
    fig.tight_layout()
    savefig(fig, "retrieved_templates.png")


def fig_model(ids_te, R_te, F_te):
    per = pd.read_csv(os.path.join(PRED, "per_sample_metrics_model.csv"))
    assert list(per.id) == list(ids_te)
    sub = read_zip_csv("AI-AtomGen-cnn_retrieval-c2db_stem-test-rmse")
    assert list(sub.id) == list(ids_te)
    P = [rec_from_poscar(s) for s in sub.prediction]
    per["cls"] = [lattice_class(r) for r in R_te]
    per["n_true"] = [len(r["species"]) for r in R_te]
    per["n_pred"] = [len(p["species"]) for p in P]
    per["t_true"] = [layer_thickness(r) for r in R_te]
    per["t_pred"] = [layer_thickness(p) for p in P]

    # --- examples. Rule (seed 1): 2 matched with RMSD < 0.1 A (hexagonal 3 atoms; rectangular >= 6 atoms),
    #     2 matched with RMSD 0.3-1.0 A (largest error group), 1 no-match with wrong atom count, 1 no-match same count.
    rng = np.random.RandomState(1)
    ok, mid = per[per.sm_match & (per.sm_rms_A < 0.1)], per[per.sm_match & per.sm_rms_A.between(0.3, 1.0)]
    bad = per[~per.sm_match]
    pools = [ok[(ok.cls == "hexagonal") & (ok.n_true == 3)], ok[(ok.cls == "rectangular") & (ok.n_true >= 6)],
             mid, mid, bad[bad.n_true != bad.n_pred], bad[bad.n_true == bad.n_pred]]
    sel = []
    for c in pools:
        c = c[~c.index.isin(sel)]
        if len(sel) == 3:  # second mid-RMSD example from a different lattice class than the first
            c2 = c[c.cls != per.cls[sel[2]]]
            c = c2 if len(c2) else c
        if len(c):
            sel.append(int(rng.choice(c.index)))
    imgs = load_images("test", sel)

    nr = len(sel)
    fig, axs = plt.subplots(nr, 5, figsize=(17, 3.4 * nr), gridspec_kw=dict(wspace=0.12, hspace=0.5, width_ratios=[1, 1, 1, 1.15, 1.15]))
    fig.subplots_adjust(left=0.03, right=0.99, top=1 - 0.8 / (3.4 * nr), bottom=0.01)
    for row, j in enumerate(sel):
        t, p, m = R_te[j], P[j], per.loc[j]
        cols = element_colors(t["species"] + p["species"])
        show_img(axs[row, 0], imgs[j], f"{F_te[j]} ({short_id(ids_te[j])})\n{match_label(m)}")
        good = m.sm_match and m.sm_rms_A < 0.1
        axs[row, 0].title.set_color("#1b7a1b" if good else ("#a05a00" if m.sm_match else "#b02020"))
        lims = union_lims(struct_extent(t), struct_extent(p))
        draw_structure(axs[row, 1], t, f"true (top): a={t['abc'][0]:.2f} b={t['abc'][1]:.2f} Å,\nγ={t['angles'][2]:.0f}°, "
                                       f"{len(t['species'])} atoms", lims=lims, cols=cols)
        marks = wrong_species_sites(p, t) if not m.sm_match else []
        tmpl = m.template_train_id.split("-")[0]
        draw_structure(axs[row, 2], p, f"predicted (top): a={p['abc'][0]:.2f} b={p['abc'][1]:.2f} Å,\nγ={p['angles'][2]:.0f}°, "
                                       f"{len(p['species'])} atoms (template {tmpl})", lims=lims, cols=cols, marks=marks)
        xs = [q[0] for q in side_coords(t) + side_coords(p)]
        xl = (min(xs) - 0.8, max(xs) + 0.8)
        zl = max(m.t_true, m.t_pred) / 2 + 1.0
        draw_side(axs[row, 3], t, "true (side view, along b)", cols=cols, xlim=xl, zlim=zl)
        draw_side(axs[row, 4], p, f"predicted (side view), Δthickness {m.t_pred - m.t_true:+.2f} Å", cols=cols, xlim=xl, zlim=zl)
    fig.suptitle("Test examples: image, true and predicted structure, top view (2×2 cells) and side view (same scale per row)",
                 fontsize=12, y=1 - 0.15 / (3.4 * nr))
    savefig(fig, "model_examples.png")

    # --- thickness error vs RMSD (limitation L2)
    mm = per[per.sm_match].copy()
    mm["dt"] = mm.t_pred - mm.t_true
    r = np.corrcoef(mm.dt.abs(), mm.sm_rms_A)[0, 1]
    hi, lo = mm[mm.sm_rms_A >= 0.1], mm[mm.sm_rms_A < 0.1]
    print(f"thickness: r(|dt|,RMSD)={r:.2f}  mean|dt| RMSD>=0.1: {hi.dt.abs().mean():.2f}  <0.1: {lo.dt.abs().mean():.2f}  "
          f"signed mean dt {mm.dt.mean():+.3f}  n_matched={len(mm)}", flush=True)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    ccls = dict(zip(CLASSES, ["#1f77b4", "#9467bd", "#2ca02c", "#d62728"]))
    for c in CLASSES:
        q = mm[mm.cls == c]
        axs[0].scatter(q.dt.abs(), q.sm_rms_A.clip(lower=3e-3), s=14, alpha=0.7, color=ccls[c], lw=0, label=f"{c} (n={len(q)})")
    axs[0].axhline(0.1, color="k", ls="--", lw=1); axs[0].text(axs[0].get_xlim()[1] * 0.98 if False else 2.9, 0.105, "0.1 Å target",
                                                             ha="right", va="bottom", fontsize=8)
    axs[0].set_xscale("symlog", linthresh=0.05); axs[0].set_yscale("log")
    axs[0].set_xlim(0, 3.0); axs[0].set_ylim(2e-3, 2.0)
    axs[0].set_xlabel("|Δ layer thickness| = |pred − true| (Å)"); axs[0].set_ylabel("StructureMatcher RMSD (Å; < 0.003 drawn at 0.003)")
    axs[0].set_title(f"Matched test samples (n={len(mm)}): r(|Δthickness|, RMSD) = {r:.2f}")
    axs[0].legend(fontsize=8, loc="lower right"); axs[0].grid(alpha=0.25, which="both")
    bins = np.linspace(-2.5, 2.5, 51)
    axs[1].hist(lo.dt.clip(-2.5, 2.5), bins, color=C_OURS, alpha=0.8, label=f"RMSD < 0.1 Å (n={len(lo)}), mean |Δ| {lo.dt.abs().mean():.2f} Å")
    axs[1].hist(hi.dt.clip(-2.5, 2.5), bins, color=C_B1, alpha=0.6, label=f"RMSD ≥ 0.1 Å (n={len(hi)}), mean |Δ| {hi.dt.abs().mean():.2f} Å")
    axs[1].axvline(0, color="k", lw=0.8)
    axs[1].set_xlabel("signed Δ layer thickness, pred − true (Å; clipped at ±2.5)"); axs[1].set_ylabel("matched test samples")
    axs[1].set_title(f"Signed thickness error (mean {mm.dt.mean():+.3f} Å: little systematic bias)")
    axs[1].legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, "model_thickness_rmsd.png")

    # --- parity a, b, c: ours vs baselines; wrong atom count marked
    fig, axs = plt.subplots(3, 3, figsize=(11.5, 11.2), sharex="col", sharey="col")
    for row, (lab, _, csvn, key, c) in enumerate(METHODS[:3]):
        ps = pd.read_csv(os.path.join(PRED, csvn))
        wrong = ~ps.natoms.astype(bool).values
        for col, prm in enumerate("abc"):
            d = read_zip_csv(f"AI-AtomGen-{key}_{prm}-c2db_stem-test-mae")
            ax = axs[row, col]
            lo_, hi_ = min(d.target.min(), d.prediction.min()) - 0.3, max(d.target.max(), d.prediction.max()) + 0.3
            ax.plot([lo_, hi_], [lo_, hi_], "k--", lw=0.8)
            ax.scatter(d.target[~wrong], d.prediction[~wrong], s=9, alpha=0.55, color=c, lw=0, label="correct atom count")
            ax.scatter(d.target[wrong], d.prediction[wrong], s=22, marker="x", color="k", lw=0.9,
                       label=f"wrong atom count (n={wrong.sum()})")
            mae = np.mean(np.abs(d.target - d.prediction))
            ax.text(0.04, 0.95, f"MAE {mae:.3f} Å", transform=ax.transAxes, va="top", fontsize=9,
                    bbox=dict(fc="white", ec="0.7", boxstyle="round,pad=0.2"))
            if row == 0:
                ax.set_title(f"lattice {prm}", fontsize=11, weight="bold")
            if row == 2:
                ax.set_xlabel(f"true {prm} (Å)")
            if col == 0:
                ax.set_ylabel(f"{lab}\npredicted (Å)", fontsize=9.5, color=c, weight="bold")
            if col == 2:
                ax.legend(fontsize=7.5, loc="lower right")
            ax.grid(alpha=0.25)
    dc = read_zip_csv("AI-AtomGen-cnn_retrieval_c-c2db_stem-test-mae")
    lowc = dc.target < 15.5
    print(f"c<15.5: n={lowc.sum()} MAE {np.abs(dc.target - dc.prediction)[lowc].mean():.2f} (pred {dc.prediction[lowc].min():.1f}-"
          f"{dc.prediction[lowc].max():.1f}), rest {np.abs(dc.target - dc.prediction)[~lowc].mean():.2f}", flush=True)
    fig.suptitle("Predicted vs true lattice lengths on the 352 test images (×: wrong number of atoms in the cell)", fontsize=12)
    fig.tight_layout()
    savefig(fig, "model_parity_abc.png")

    # --- match rate per lattice class and atoms per cell (baseline 2 is 0 everywhere)
    b1 = pd.read_csv(os.path.join(PRED, METHODS[1][2]))
    ab = pd.read_csv(os.path.join(PRED, METHODS[3][2]))
    per["b1_sm"], per["abl_sm"] = b1.sm_match.values, ab.sm_match.values
    print(f"check: SM rate ours {per.sm_match.mean():.3f}, ablation {per.abl_sm.mean():.3f}, baseline1 {per.b1_sm.mean():.3f}", flush=True)
    per["low_rmsd"] = per.sm_match & (per.sm_rms_A < 0.1)
    per["nbin"] = pd.cut(per.n_true, [0, 3, 4, 6, 8, 100], labels=["≤3", "4", "5–6", "7–8", ">8"])
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw=dict(width_ratios=[4, 5]))
    for ax, grp, order, xl in [(axs[0], "cls", CLASSES, "true 2D lattice class"),
                               (axs[1], "nbin", ["≤3", "4", "5–6", "7–8", ">8"], "true atoms per unit cell")]:
        g = per.groupby(grp, observed=False)
        n = g.size().reindex(order)
        x = np.arange(len(order))
        bars = [(g.sm_match.mean().reindex(order), C_OURS, "ours: StructureMatcher.fit match", None),
                (g.low_rmsd.mean().reindex(order), C_OURS, "ours: matched and RMSD < 0.1 Å", "//"),
                (g.abl_sm.mean().reindex(order), C_ABL, "ablation (lattice-only retrieval): match", None),
                (g.b1_sm.mean().reindex(order), C_B1, "baseline 1: match", None)]
        for k, (v, c, lab, hatch) in enumerate(bars):
            b = ax.bar(x + (k - 1.5) * 0.2, v, 0.2, color=c if hatch is None else "white", ec=c, hatch=hatch, lw=1.2, label=lab)
            ax.bar_label(b, fmt="%.2f", fontsize=6.5, padding=1)
        ax.set_xticks(x); ax.set_xticklabels([f"{o}\n(n={int(m)})" for o, m in zip(order, n.fillna(0))])
        ax.set_ylim(0, 1.12); ax.set_xlabel(xl); ax.set_ylabel("fraction of test images")
        ax.grid(axis="y", alpha=0.25)
    axs[0].set_title("By lattice class"); axs[1].set_title("By atoms per cell")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.06), frameon=False)
    fig.suptitle("Test-split match rate by structure type (baseline 2, FFT-NN, matches 0 everywhere: it ignores the formula)", fontsize=11)
    fig.tight_layout()
    savefig(fig, "model_match_by_class.png")


def fig_fft_scale(R_te):
    """Limitation L4: the pixel size is not fixed. Estimate the period of the lowest-order Bragg ring from the
    radially averaged power spectrum (estimate only) and compare with the true lattice constant a."""
    imgs = load_images("test", range(len(R_te)))
    yy, xx = np.mgrid[:256, :256]
    rad = np.hypot(yy - 128, xx - 128).round().astype(int)
    win = np.outer(np.hanning(256), np.hanning(256))
    per_px = []
    for i in range(len(R_te)):
        x = imgs[i].astype(float); x = (x - x.mean()) * win
        Pw = np.abs(np.fft.fftshift(np.fft.fft2(x))) ** 2
        prof = np.bincount(rad.ravel(), Pw.ravel()) / np.bincount(rad.ravel())
        k = np.arange(len(prof))
        sl = slice(4, 90)
        pk = prof[sl]
        # local maxima above 30 % of the strongest; take the lowest frequency one
        loc = [q for q in range(1, len(pk) - 1) if pk[q] >= pk[q - 1] and pk[q] >= pk[q + 1] and pk[q] > 0.3 * pk.max()]
        kk = k[sl][loc[0]] if loc else k[sl][pk.argmax()]
        per_px.append(256 / kk)
    per_px = np.array(per_px)
    a = np.array([r["abc"][0] for r in R_te])
    cls = np.array([lattice_class(r) for r in R_te])
    rr = np.corrcoef(per_px, a)[0, 1]
    ratio = per_px / a
    print(f"fft scale: r(period,a)={rr:.2f}, px/A 10-90%: {np.percentile(ratio, 10):.1f}-{np.percentile(ratio, 90):.1f}", flush=True)
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ccls = dict(zip(CLASSES, ["#1f77b4", "#9467bd", "#2ca02c", "#d62728"]))
    for c in CLASSES:
        axs[0].scatter(a[cls == c], per_px[cls == c], s=12, alpha=0.7, color=ccls[c], lw=0, label=c)
    axs[0].set_xlabel("true lattice a (Å)"); axs[0].set_ylabel("estimated fringe period = 256 / ring index (px)")
    axs[0].set_title(f"FFT period vs true a, all 352 test images (r = {rr:.2f})", fontsize=10)
    axs[0].legend(fontsize=8); axs[0].grid(alpha=0.25)
    axs[1].hist(ratio, 40, color=C_OURS)
    axs[1].set_xlabel("estimated period / true a (px per Å)"); axs[1].set_ylabel("test images")
    axs[1].set_title(f"Implied pixel scale: 10–90 % range {np.percentile(ratio, 10):.1f}–{np.percentile(ratio, 90):.1f} px/Å", fontsize=10)
    fig.suptitle("The image pixel size is not fixed: the fringe period takes a few values (256/k px) almost independent of a\n"
                 "(estimate: lowest-order peak of the radially averaged power spectrum; indicative only)", fontsize=10.5)
    fig.tight_layout()
    savefig(fig, "source_fft_scale.png")




def main():
    which = sys.argv[1:] or ["source", "schematic", "model"]
    ids_tr, R_tr, F_tr = load_meta("train")
    ids_te, R_te, F_te = load_meta("test")
    if "source" in which:
        fig_source(ids_tr, R_tr, F_tr, ids_te, R_te, F_te)
        fig_fft_scale(R_te)
    if "schematic" in which:
        fig_schematic()
    if "model" in which:
        fig_accuracy()
        fig_templates(ids_tr, R_tr, F_tr, ids_te, R_te, F_te)
        fig_model(ids_te, R_te, F_te)


if __name__ == "__main__":
    main()
