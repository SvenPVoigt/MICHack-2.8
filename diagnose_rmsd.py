"""Why the mean RMSD misses 0.1 A: replace one part of the prediction by its true value at a time.
ANALYSIS ONLY: these runs use the test answers and are upper bounds, not achievable results.
Run after main.py:  python diagnose_rmsd.py   (needs DATA_DIR and ./_pkgs like main.py).
Writes results/rmsd_diagnosis.json and results/rmsd_diagnosis_per_sample.csv."""
import os, sys, io, json, zipfile, warnings
warnings.filterwarnings("ignore")
D = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("DATA_DIR", os.path.join(D, "data/huggingface_microscopygpt-c2db-stem/data"))
sys.path.insert(0, D); sys.path.append(os.path.join(D, "_pkgs")); os.chdir(D)
import numpy as np, pandas as pd
import multiprocessing as mproc
import main as M
from common import load_split, rec_to_structure
from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher

SM = StructureMatcher()
SM_NP = StructureMatcher(primitive_cell=False)   # get_s2_like_s1 needs primitive_cell=False (decomposition only)
W, CMODE = (0, 0, 0.5, 6, 0.5), "pred"   # Direct config (same as psp/work/run.py)

def score(pt):
    p, t = rec_to_structure(pt[0]), rec_to_structure(pt[1])
    try:
        ok = bool(SM.fit(p, t)); rms = SM.get_rms_dist(p, t) if ok else None
    except Exception:
        return False, np.nan
    m = ok and rms is not None
    return m, (rms[0] * (t.volume / len(t)) ** (1 / 3) if m else np.nan)

def zoff(r):
    d = r["frac"][:, 2] - 0.5; d -= np.round(d); return d * r["abc"][2]
def thick(r):
    z = zoff(r); return float(z.max() - z.min())

def with_lattice(p, t):
    """Oracle lattice: keep template Cartesian z offsets, set a, b, c and all angles to the true ones."""
    p = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in p.items()}
    z = (p["frac"][:, 2] - 0.5) * p["abc"][2]
    p["abc"] = t["abc"].copy(); p["angles"] = t["angles"].copy()
    p["frac"][:, 2] = 0.5 + z / p["abc"][2]
    return p

def with_thick(p, target):
    p = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in p.items()}
    z = (p["frac"][:, 2] - 0.5) * p["abc"][2]; th = z.max() - z.min()
    if th < 0.05 or target <= 0: return p
    mid = 0.5 * (z.max() + z.min()); z = mid + (z - mid) * target / th
    p["frac"][:, 2] = 0.5 + z / p["abc"][2]
    return p

def split_inplane(pt):
    """Approximate in-plane / z split of the squared displacement after StructureMatcher alignment:
    prediction mapped onto the target setting (get_s2_like_s1), per-site Cartesian diffs in the target lattice,
    rigid translation removed. Returns z share of the summed squared displacement."""
    p, t = rec_to_structure(pt[0]), rec_to_structure(pt[1])
    try:
        s2 = SM_NP.get_s2_like_s1(t, p)
        if s2 is None or len(s2) != len(t): return np.nan
        df = np.array([t.lattice.get_fractional_coords(s.coords) for s in s2]) - t.frac_coords
        df -= np.round(df)
        dc = df @ t.lattice.matrix; dc -= dc.mean(0)
        # rotate to a frame where the layer normal is z: target c is along z only for gamma-only cells; use normal of a x b
        n = np.cross(t.lattice.matrix[0], t.lattice.matrix[1]); n /= np.linalg.norm(n)
        dz2 = ((dc @ n) ** 2).sum(); tot = (dc ** 2).sum()
        return float(dz2 / tot) if tot > 0 else np.nan
    except Exception:
        return np.nan

def stats(m, r):
    rr = r[m]
    q = np.sort(rr); k = int(round(0.9 * len(q)))
    return dict(n=int(len(m)), n_matched=int(m.sum()), match_rate=float(m.mean()),
                mean=float(rr.mean()), median=float(np.median(rr)),
                p75=float(np.percentile(rr, 75)), p90=float(np.percentile(rr, 90)), p95=float(np.percentile(rr, 95)),
                share_above_0p1=float((rr > 0.1).mean()), share_above_0p3=float((rr > 0.3).mean()),
                mean_without_worst10pct=float(q[:k].mean()),
                share_of_sum_from_worst10pct=float(q[k:].sum() / q.sum()))

if __name__ == "__main__":
    ids_tr, X_tr, R_tr, F_tr = load_split("train")
    ids_te, X_te, R_te, F_te = load_split("test")
    zt = np.load(f"{D}/cache/cnn_fulltrain_e40.npz", allow_pickle=True)
    pt = list(zt["res"])[0]; ret = M.Retriever(R_tr, F_tr, zt["train_emb"])
    chosen, P_dir, maps = [], [], []
    for j, f in enumerate(F_te):
        cand, T = ret.score_terms(pt, j, f)
        i = cand[np.argmin(T @ np.asarray(W))]
        mp, _ = ret.mapping(i, f)
        chosen.append(int(i)); P_dir.append(M.build(R_tr[i], mp, pt["abc"][j], CMODE))
    # sanity vs shipped Direct predictions
    with zipfile.ZipFile(f"{D}/predictions/AI-AtomGen-cnn_retrieval-c2db_stem-test-rmse.csv.zip") as zz:
        df = pd.read_csv(io.BytesIO(zz.read(zz.namelist()[0])))
    Pd = [Structure.from_str(p.replace("\\n", "\n"), fmt="poscar") for p in df["prediction"]]
    same = int(sum(np.allclose(rec_to_structure(p).lattice.abc, s.lattice.abc, atol=1e-3) for p, s in zip(P_dir, Pd)))
    assert list(df["id"]) == list(ids_te.id)

    P_lat = [with_lattice(p, t) for p, t in zip(P_dir, R_te)]
    P_th = [with_thick(p, thick(t)) for p, t in zip(P_dir, R_te)]
    P_lt = [with_thick(with_lattice(p, t), thick(t)) for p, t in zip(P_dir, R_te)]

    # retrieval ceiling candidates: same anonymous formula key AND same number of atoms; true lattice; template z offsets
    cand_jobs, cand_idx = [], []
    for j, (f, t) in enumerate(zip(F_te, R_te)):
        for i in ret.candidates(f):
            if len(R_tr[i]["species"]) != len(t["species"]): continue
            mp, _ = ret.mapping(i, f)
            if mp is None: continue
            p = M.build(R_tr[i], mp, None, "template")
            cand_jobs.append((with_lattice(p, t), t)); cand_idx.append((j, int(i)))
    with mproc.get_context("spawn").Pool(min(32, os.cpu_count())) as pool:   # spawn: fork after torch import segfaulted
        sc = lambda P: [np.array(x) for x in zip(*pool.map(score, list(zip(P, R_te)), chunksize=4))]
        md, rd = sc(P_dir); ml, rl = sc(P_lat); mth, rth = sc(P_th); mlt, rlt = sc(P_lt)
        zshare = np.array(pool.map(split_inplane, list(zip(P_dir, R_te)), chunksize=4))
        cres = pool.map(score, cand_jobs, chunksize=16)
    n = len(R_te)
    best_r = np.full(n, np.nan); best_i = np.full(n, -1); ncand = np.zeros(n, int); chosen_r = np.full(n, np.nan)
    for (j, i), (m, r) in zip(cand_idx, cres):
        ncand[j] += 1
        if i == chosen[j] and m: chosen_r[j] = r
        if m and (np.isnan(best_r[j]) or r < best_r[j]): best_r[j], best_i[j] = r, i
    has = ~np.isnan(best_r)
    tmpl_th = np.array([thick(R_tr[i]) for i in chosen]); true_th = np.array([thick(t) for t in R_te])

    S = dict(direct=stats(md, rd), oracle_lattice=stats(ml, rl), oracle_thickness=stats(mth, rth),
             oracle_lattice_and_thickness=stats(mlt, rlt))
    # common-matched comparisons
    c = md & ml & mth
    S["common_matched_direct_lattice_thickness"] = dict(n=int(c.sum()), direct=float(rd[c].mean()),
        oracle_lattice=float(rl[c].mean()), oracle_thickness=float(rth[c].mean()))
    # in-plane / z split (Direct, matched)
    zz = zshare[md]; ok = ~np.isnan(zz)
    r2 = rd[md][ok] ** 2
    S["inplane_vs_z_split_direct_matched"] = dict(n_done=int(ok.sum()), n_matched=int(md.sum()),
        z_share_of_total_sq_disp_pooled=float((zz[ok] * r2).sum() / r2.sum()),
        z_share_median_per_structure=float(np.median(zz[ok])),
        rmsd_inplane_only_mean=float(np.mean(np.sqrt((1 - zz[ok]) * r2))),
        rmsd_z_only_mean=float(np.mean(np.sqrt(zz[ok] * r2))),
        note="approximate: StructureMatcher(primitive_cell=False).get_s2_like_s1 mapping, Cartesian diffs in target lattice, translation removed; share applied to the RMSD-A value")
    # retrieval ceiling
    S["retrieval_ceiling_oracle"] = dict(
        restriction="candidates = training structures with the same anonymous reduced formula and the same number of atoms; element substitution as in Direct; true lattice and angles; template Cartesian z offsets",
        n_test=n, n_candidate_pairs=len(cand_jobs), median_candidates_per_test=float(np.median(ncand)),
        share_no_candidate=float((ncand == 0).mean()), share_no_matching_template=float((~has).mean()),
        best_mean=float(np.nanmean(best_r)), best_median=float(np.nanmedian(best_r)),
        share_best_below_0p1_of_all=float((best_r < 0.1).mean()),
        share_best_below_0p1_of_those_with_match=float((best_r[has] < 0.1).mean()),
        direct_picked_oracle_best=float(np.mean([best_i[j] == chosen[j] for j in range(n) if has[j]])),
        direct_template_within_0p02_of_best=float(np.mean([(chosen_r[j] - best_r[j]) <= 0.02 for j in range(n) if has[j] and not np.isnan(chosen_r[j])] + [False] * int(np.sum(has & np.isnan(chosen_r))))),
        best_mean_on_direct_matched=float(np.nanmean(best_r[md & has])),
        direct_mean_on_same=float(rd[md & has].mean()))
    # wrong-template share
    hi = md & (rd > 0.1)
    S["fix_of_direct_above_0p1"] = dict(n=int(hi.sum()),
        below_0p1_with_oracle_template=int((hi & (best_r < 0.1)).sum()),
        below_0p1_with_oracle_thickness=int((hi & mth & (rth < 0.1)).sum()),
        below_0p1_with_oracle_lattice=int((hi & ml & (rl < 0.1)).sum()),
        below_0p1_with_oracle_lattice_and_thickness=int((hi & mlt & (rlt < 0.1)).sum()))
    S["sanity"] = dict(rebuilt_direct_lattice_identical_to_shipped=f"{same}/{n}")
    S["corr_abs_thickness_error_vs_rmsd_direct_matched"] = float(np.corrcoef(np.abs(tmpl_th - true_th)[md], rd[md])[0, 1])
    S["microscopygpt_reference_rmsd"] = "Neither solutions/2.8/deliverable/README.md nor data/2.8/README.md states an RMSD value for MicroscopyGPT; the data README only sets the target 'RMSD below 0.1 A'."
    S["label"] = "ORACLE diagnostics use test ground truth; they are analysis-only upper bounds, not achievable results."
    json.dump(S, open(f"{D}/results/rmsd_diagnosis.json", "w"), indent=2)
    pd.DataFrame(dict(id=ids_te.id, template_train_id=[ids_tr.id[i] for i in chosen],
        match_direct=md, rmsd_direct=rd, match_oracle_lattice=ml, rmsd_oracle_lattice=rl,
        match_oracle_thickness=mth, rmsd_oracle_thickness=rth, match_oracle_lat_thick=mlt, rmsd_oracle_lat_thick=rlt,
        z_share_sq_disp=zshare, n_ceiling_candidates=ncand,
        oracle_best_template_id=[ids_tr.id[i] if i >= 0 else "" for i in best_i], rmsd_oracle_best_template=best_r,
        rmsd_direct_template_true_lattice=chosen_r, thickness_template=tmpl_th, thickness_true=true_th)
    ).to_csv(f"{D}/results/rmsd_diagnosis_per_sample.csv", index=False)
    print(json.dumps(S, indent=1))
