"""Shared utilities: data loading, structure parsing/serialisation, metrics.

Data are read (read-only) from $DATA_DIR (default ./data/huggingface_microscopygpt-c2db-stem/data).  pymatgen/jarvis-tools live in ./_pkgs
(installed with `pip install --no-deps --target _pkgs`, see requirements.txt).
"""
import io
import os
import re
import sys
import itertools

import numpy as np
import pandas as pd
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "_pkgs"))

from pymatgen.core import Composition, Element, Lattice, Structure  # noqa: E402
from pymatgen.analysis.structure_matcher import StructureMatcher  # noqa: E402

DATA = os.environ.get("DATA_DIR", os.path.join(HERE, "data", "huggingface_microscopygpt-c2db-stem", "data"))


# ----------------------------------------------------------------------------- parsing
def parse_answer(ans):
    """Answer text -> dict(abc, angles, species, frac)."""
    txt = ans.strip().split(". The miller")[0]
    lines = [l for l in txt.split("\n") if l.strip()]
    abc = [float(x) for x in lines[0].split()]
    ang = [float(x) for x in lines[1].split()]
    sp, fr = [], []
    for l in lines[2:]:
        t = l.split()
        sp.append(t[0])
        fr.append([float(x) for x in t[1:4]])
    return dict(abc=np.array(abc), angles=np.array(ang), species=sp, frac=np.array(fr))


def parse_formula(question):
    m = re.search(r"chemical formula is (\S+?)\. Generate", question)
    return m.group(1)


def load_split(split):
    df = pd.read_parquet(f"{DATA}/{split}-00000-of-00001.parquet")
    imgs = np.stack([np.array(Image.open(io.BytesIO(b["bytes"])).convert("L")) for b in df["image"]])
    recs = [parse_answer(a) for a in df["answer"]]
    formulas = [parse_formula(q) for q in df["question"]]
    return df[["id"]].reset_index(drop=True), imgs, recs, formulas


def rec_to_structure(r):
    lat = Lattice.from_parameters(*r["abc"], *r["angles"])
    return Structure(lat, r["species"], r["frac"])


def rec_to_text(r):
    """Same text format as the dataset answers (MicroscopyGPT style)."""
    s = "\n%.2f %.2f %.2f\n%d %d %d\n" % (*r["abc"], *np.round(r["angles"]))
    s += "\n".join("%s %.3f %.3f %.3f" % (e, *f) for e, f in zip(r["species"], r["frac"]))
    return s + ". The miller index is (0 0 1). "


def rec_to_poscar(r, comment="System"):
    """VASP POSCAR string (what jarvis-leaderboard AtomGen csv stores, newlines escaped as '\\n')."""
    lat = Lattice.from_parameters(*r["abc"], *r["angles"]).matrix
    els = []
    for e in r["species"]:
        if e not in els:
            els.append(e)
    lines = [comment, "1.0"] + ["%.8f %.8f %.8f" % tuple(v) for v in lat]
    lines.append(" ".join(els))
    lines.append(" ".join(str(r["species"].count(e)) for e in els))
    lines.append("direct")
    for e in els:
        for s, f in zip(r["species"], r["frac"]):
            if s == e:
                lines.append("%.6f %.6f %.6f %s" % (*np.mod(f, 1.0), e))
    return "\n".join(lines) + "\n"


def full_comp(r):
    return Composition(" ".join(r["species"]))


def anon_key(formula):
    """Sorted reduced stoichiometry, e.g. MoSSe -> (1,1,1), MoS2 -> (1,2)."""
    c = Composition(formula).reduced_composition
    return tuple(sorted(int(round(v)) for v in c.values()))


# ----------------------------------------------------------------------------- metrics
_SM = StructureMatcher()  # pymatgen defaults: ltol=0.2, stol=0.3, angle_tol=5 (as used by JARVIS / CDVAE-style match rate)


def frac_rms_shift(p, t):
    """RMS of fractional-coordinate distances (periodic) after best origin shift and best
    permutation within each species. Inputs are recs with identical composition."""
    from scipy.optimize import linear_sum_assignment
    sp_p, sp_t = np.array(p["species"]), np.array(t["species"])
    fp, ft = p["frac"], t["frac"]
    # candidate shifts: align any pred atom of the rarest species to any target atom of that species
    els = sorted(set(sp_t), key=lambda e: ((sp_t == e).sum(), e))
    e0 = els[0]
    best = np.inf
    for i in np.where(sp_p == e0)[0]:
        for j in np.where(sp_t == e0)[0]:
            sh = ft[j] - fp[i]
            tot = 0.0
            for e in els:
                A = fp[sp_p == e] + sh
                B = ft[sp_t == e]
                d = A[:, None, :] - B[None, :, :]
                d -= np.round(d)
                D = (d ** 2).sum(-1)
                ri, ci = linear_sum_assignment(D)
                tot += D[ri, ci].sum()
            best = min(best, np.sqrt(tot / len(sp_t)))
    return best


def evaluate(preds, trues, return_rows=False):
    """preds/trues: lists of recs. Returns dict of metrics."""
    rows = []
    for p, t in zip(preds, trues):
        row = {}
        for k, n in enumerate("abc"):
            row["ae_" + n] = abs(p["abc"][k] - t["abc"][k])
        for k, n in enumerate(["alpha", "beta", "gamma"]):
            row["ae_" + n] = abs(p["angles"][k] - t["angles"][k])
        cp, ct = full_comp(p), full_comp(t)
        row["comp_exact"] = cp.almost_equals(ct) and len(p["species"]) == len(t["species"])
        row["reduced_comp"] = cp.reduced_composition.almost_equals(ct.reduced_composition)
        row["element_set"] = set(p["species"]) == set(t["species"])
        row["natoms"] = len(p["species"]) == len(t["species"])
        latok = np.all(np.abs(p["abc"] - t["abc"]) / t["abc"] < 0.05) and np.all(
            np.abs(p["angles"] - t["angles"]) / t["angles"] < 0.05)
        row["lattice_5pct"] = bool(latok)
        rmsf = frac_rms_shift(p, t) if row["comp_exact"] else np.inf
        row["frac_rms"] = rmsf
        row["strict_match"] = bool(row["comp_exact"] and latok and rmsf < 0.1)
        # pymatgen StructureMatcher
        sp, st = rec_to_structure(p), rec_to_structure(t)
        # match = StructureMatcher.fit (applies the stol cut); the RMS is reported only for fit-matched pairs.
        # (get_rms_dist alone returns a value for any lattice match without the stol cut.)
        try:
            ok = bool(_SM.fit(sp, st))
            rms = _SM.get_rms_dist(sp, st) if ok else None
        except Exception:
            ok, rms = False, None
        row["sm_match"] = ok and rms is not None
        if rms is not None:
            # pymatgen normalises by (V/n)^(1/3); convert back to Angstrom with the target cell
            row["sm_rms_norm"] = rms[0]
            row["sm_rms_A"] = rms[0] * (st.volume / len(st)) ** (1 / 3)
        else:
            row["sm_rms_norm"] = np.nan
            row["sm_rms_A"] = np.nan
        rows.append(row)
    df = pd.DataFrame(rows)
    out = {
        "mae_a_A": df.ae_a.mean(), "mae_b_A": df.ae_b.mean(), "mae_c_A": df.ae_c.mean(),
        "mae_alpha_deg": df.ae_alpha.mean(), "mae_beta_deg": df.ae_beta.mean(), "mae_gamma_deg": df.ae_gamma.mean(),
        "composition_exact_acc": df.comp_exact.mean(), "reduced_composition_acc": df.reduced_comp.mean(),
        "element_set_acc": df.element_set.mean(), "natoms_acc": df.natoms.mean(),
        "lattice_within_5pct": df.lattice_5pct.mean(), "strict_match_rate": df.strict_match.mean(),
        "structurematcher_match_rate": df.sm_match.mean(),
        "structurematcher_mean_rms_norm_matched": df.sm_rms_norm.mean(),
        "structurematcher_mean_rms_A_matched": df.sm_rms_A.mean(),
        "structurematcher_median_rms_A_matched": df.sm_rms_A.median(),
        "frac_matched_and_rmsd_below_0.1A": (df.sm_rms_A < 0.1).mean(),
    }
    out = {k: (None if pd.isna(v) else float(v)) for k, v in out.items()}
    return (out, df) if return_rows else out
