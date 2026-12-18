"""Second-pass checks for the headline model, computed from the shipped csv.zip (no retraining):
  1. RMSD under an alternative definition (own-lattice Cartesian RMSD), next to the headline one.
  2. Headline metrics with the test items removed that match a training structure (near-duplicates).
Usage: python extra_metrics.py     (needs DATA_DIR and ./_pkgs like main.py). Writes results/extra_metrics.json.
"""
import os, sys, io, json, zipfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pandas as pd
from common import parse_answer, rec_to_structure, DATA
from pymatgen.core import Structure, Lattice
from pymatgen.analysis.structure_matcher import StructureMatcher

path = os.path.join(HERE, "predictions", "AI-AtomGen-cnn_retrieval-c2db_stem-test-rmse.csv.zip")
with zipfile.ZipFile(path) as z:
    df = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])))
T = [Structure.from_str(t.replace("\\n", "\n"), fmt="poscar") for t in df["target"]]
P = [Structure.from_str(p.replace("\\n", "\n"), fmt="poscar") for p in df["prediction"]]
SM = StructureMatcher()   # ltol 0.2, stol 0.3, angle_tol 5
SM_MAP = StructureMatcher(primitive_cell=False)   # same tolerances; get_s2_like_s1 needs primitive_cell=False

from scipy.optimize import linear_sum_assignment


def own_lattice_rmsd(p, t):
    """ALTERNATIVE definition: Cartesian RMSD in Angstrom with every structure kept in its OWN lattice, so lattice-size
    error counts. The prediction is put into the target's setting with StructureMatcher.get_s2_like_s1 (rigid, no
    rescaling), atoms are paired per species (Hungarian, nearest periodic image), the mean displacement (rigid shift)
    is removed. Returns None if pymatgen finds no mapping or the mapped cell has a different number of sites."""
    try:
        q = SM_MAP.get_s2_like_s1(t, p)
    except Exception:
        q = None
    if q is None or len(q) != len(t):
        return None
    # get_s2_like_s1 may return a rotated/inverted basis; rebuild both lattices from their parameters in one
    # common orientation convention so that only cell shape/size differences remain
    Lt = Lattice.from_parameters(*t.lattice.abc, *t.lattice.angles).matrix
    Lq = Lattice.from_parameters(*q.lattice.abc, *q.lattice.angles).matrix
    ft, fq = t.frac_coords, q.frac_coords
    st, sq = [str(x.specie) for x in t], [str(x.specie) for x in q]
    disp = np.zeros((len(t), 3))
    for el in set(st):
        it = [i for i, e in enumerate(st) if e == el]; iq = [i for i, e in enumerate(sq) if e == el]
        if len(it) != len(iq):
            return None
        D = np.zeros((len(it), len(iq), 3))
        for x, i in enumerate(it):
            for y, j in enumerate(iq):
                d = fq[j] - ft[i]; d -= np.round(d)
                D[x, y] = (ft[i] + d) @ Lq - ft[i] @ Lt
        r, c = linear_sum_assignment((D ** 2).sum(-1))
        for x, y in zip(r, c):
            disp[it[x]] = D[x, y]
    disp -= disp.mean(0)
    return float(np.sqrt((disp ** 2).sum(1).mean()))


rows = []
for p, t in zip(P, T):
    r = {"ae_a": abs(p.lattice.a - t.lattice.a)}
    unit = (t.volume / len(t)) ** (1 / 3)
    ok = bool(SM.fit(p, t)); rms = SM.get_rms_dist(p, t) if ok else None
    r["match"] = ok and rms is not None
    r["rms_norm"] = rms[0] if rms else np.nan
    r["rmsd_A_headline"] = rms[0] * unit if rms else np.nan
    alt = own_lattice_rmsd(p, t) if r["match"] else None
    r["rmsd_A_own_lattice"] = np.nan if alt is None else alt
    rows.append(r)
R = pd.DataFrame(rows)

# near-duplicates: test target matches >= 1 train structure of the same reduced formula (default StructureMatcher.fit)
tr = pd.read_parquet(f"{DATA}/train-00000-of-00001.parquet", columns=["answer"])
by = {}
for a in tr.answer:
    s = rec_to_structure(parse_answer(a)); by.setdefault(s.composition.reduced_formula, []).append(s)
R["near_dup"] = [any(SM.fit(t, s) for s in by.get(t.composition.reduced_formula, [])) for t in T]
R.insert(0, "id", df["id"])


def summ(d):
    m = d[d.match]; alt = m.rmsd_A_own_lattice.dropna()
    return {"n": int(len(d)), "mae_a_A": float(d.ae_a.mean()), "match_rate": float(d.match.mean()), "n_matched": int(len(m)),
            "rms_normalised_mean_matched": float(m.rms_norm.mean()),
            "rmsd_A_headline": {"mean_matched": float(m.rmsd_A_headline.mean()), "median_matched": float(m.rmsd_A_headline.median()),
                                "frac_all_matched_and_below_0.1A": float((d.rmsd_A_headline < 0.1).mean())},
            "rmsd_A_own_lattice": {"n_computed": int(len(alt)), "mean": float(alt.mean()), "median": float(alt.median()),
                                   "frac_all_below_0.1A": float((d.rmsd_A_own_lattice < 0.1).mean())}}


out = {
    "evaluated_on": "real ground truth = C2DB reference structures for simulated STEM images; official 352-image test split; "
                    "computed from predictions/AI-AtomGen-cnn_retrieval-c2db_stem-test-rmse.csv.zip",
    "definitions": {
        "rmsd_A_headline": "HEADLINE definition (as in results.json). StructureMatcher() defaults; get_rms_dist normalised RMS x "
                           "(V_target/N_target)^(1/3). pymatgen rescales both cells to equal volume and measures distances in the "
                           "average lattice, so lattice-size error is removed.",
        "rmsd_A_own_lattice": "ALTERNATIVE definition. Cartesian RMSD with each structure in its own lattice (prediction put in the "
                              "target setting by get_s2_like_s1, per-species Hungarian pairing, mean displacement removed), so "
                              "lattice-size error counts. Diagnostic only: depends on the origin/wrapping convention of the supplied cells. Computed for matched pairs where the mapped cell has the same site count.",
        "rms_normalised_mean_matched": "dimensionless RMS as returned by pymatgen (CDVAE-style); not comparable to an Angstrom threshold",
        "near_duplicate": "test structure for which StructureMatcher().fit(test, train) is True against at least one training structure of the same reduced formula",
    },
    "all_test": summ(R),
    "without_near_duplicates": summ(R[~R.near_dup]),
    "near_duplicates_only": summ(R[R.near_dup]),
}
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
json.dump(out, open(os.path.join(HERE, "results", "extra_metrics.json"), "w"), indent=2)
R.to_csv(os.path.join(HERE, "results", "extra_metrics_per_sample.csv"), index=False)
print(json.dumps({k: out[k] for k in ["all_test", "without_near_duplicates", "near_duplicates_only"]}, indent=1))
