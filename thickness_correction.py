"""Layer-thickness correction of the retrieved templates (the final method).
Rescales each template's layer thickness by the ratio of mean atomic radii (given formula / template formula).
Run after main.py:  python thickness_correction.py   (needs DATA_DIR and ./_pkgs like main.py).
Writes results/thickness_correction.json, results/thickness_correction_per_sample.csv and
predictions/AI-AtomGen-cnn_retrieval_thickness-c2db_stem-test-rmse.csv.zip."""
import os, sys, io, json, zipfile
D = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("DATA_DIR", os.path.join(D, "data/huggingface_microscopygpt-c2db-stem/data"))
sys.path.insert(0, D); sys.path.append(os.path.join(D, "_pkgs")); os.chdir(D)
import numpy as np, pandas as pd
import main as M
from common import load_split, rec_to_structure, rec_to_poscar
from pymatgen.core import Structure, Composition, Element
from pymatgen.analysis.structure_matcher import StructureMatcher
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold
SM = StructureMatcher()
W, CMODE = (0, 0, 0.5, 6, 0.5), "pred"

def score(p, t):
    ok = bool(SM.fit(p, t)); rms = SM.get_rms_dist(p, t) if ok else None
    m = ok and rms is not None
    return m, (rms[0] * (t.volume / len(t)) ** (1/3) if m else np.nan)

def zoff(rec):
    d = rec["frac"][:, 2] - 0.5; d -= np.round(d); return d * rec["abc"][2]
def thick(rec):
    z = zoff(rec); return float(z.max() - z.min())
def rad(sp):
    return float(np.mean([Element(s).atomic_radius or 1.5 for s in sp]))

def predict_items(ret, pred, F):
    items = []
    for j, f in enumerate(F):
        cand, T = ret.score_terms(pred, j, f)
        i = cand[np.argmin(T @ np.asarray(W))]
        mp, _ = ret.mapping(i, f)
        p = M.build(ret.recs[i], mp, pred["abc"][j], CMODE)
        tr = ret.recs[i]
        items.append(dict(p=p, tmpl_species=list(tr["species"]), t_th=thick(tr)))
    return items

def feats(it):
    p = it["p"]; rt, rs = rad(it["tmpl_species"]), rad(p["species"])
    return [it["t_th"], rs / rt, rs, rt, p["abc"][0], p["abc"][1], len(p["species"]), p["angles"][2]]

def apply(p, target_th):
    p = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in p.items()}
    z = (p["frac"][:, 2] - 0.5) * p["abc"][2]
    th = z.max() - z.min()
    if th < 0.05 or not np.isfinite(target_th) or target_th <= 0:
        return p
    mid = 0.5 * (z.max() + z.min())
    z = mid + (z - mid) * target_th / th
    p["frac"][:, 2] = 0.5 + z / p["abc"][2]
    return p

def evalset(P, R):
    out = [score(rec_to_structure(p), rec_to_structure(r)) for p, r in zip(P, R)]
    m = np.array([o[0] for o in out]); r = np.array([o[1] for o in out])
    return m, r

ids_tr, X_tr, R_tr, F_tr = load_split("train")
ids_te, X_te, R_te, F_te = load_split("test")
rng = np.random.RandomState(0); perm = rng.permutation(len(R_tr)); nval = int(0.15 * len(R_tr))
va, fi = np.sort(perm[:nval]), np.sort(perm[nval:])
sub = lambda L, idx: [L[i] for i in idx]
z = np.load(f"{D}/cache/cnn_trainfit_e40.npz", allow_pickle=True)
pv = list(z["res"])[0]; retA = M.Retriever(sub(R_tr, fi), sub(F_tr, fi), z["train_emb"])
Rva, Fva = sub(R_tr, va), sub(F_tr, va)
H = predict_items(retA, pv, Fva)
Xh = np.array([feats(it) for it in H]); yth = np.array([thick(r) for r in Rva])
# candidates on hold-out (CV inside hold-out for the regressor)
cand = {}
cand["none"] = Xh[:, 0].copy()
cand["radius_ratio"] = Xh[:, 0] * Xh[:, 1]
for nm, tgt in [("gbr_abs", "abs"), ("gbr_ratio", "ratio")]:
    cv = np.zeros(len(H))
    for trn, tst in KFold(5, shuffle=True, random_state=0).split(Xh):
        y = yth if tgt == "abs" else np.where(Xh[:, 0] > 0.05, yth / np.maximum(Xh[:, 0], 0.05), 1.0)
        g = GradientBoostingRegressor(random_state=0, n_estimators=200, max_depth=3, learning_rate=0.05).fit(Xh[trn], y[trn])
        pr = g.predict(Xh[tst]); cv[tst] = pr if tgt == "abs" else pr * Xh[tst, 0]
    cand[nm] = cv
hold = {}
for nm, th in cand.items():
    P = [apply(it["p"], t) if nm != "none" else it["p"] for it, t in zip(H, th)]
    m, r = evalset(P, Rva)
    hold[nm] = dict(match_rate=float(m.mean()), rmsd_mean=float(np.nanmean(r[m])), thick_mae=float(np.mean(np.abs(th - yth))), m=m, r=r)
    print("holdout", nm, {k: v for k, v in hold[nm].items() if k not in "mr"}, flush=True)
best = min(hold, key=lambda k: hold[k]["rmsd_mean"] - (0 if hold[k]["match_rate"] >= hold["none"]["match_rate"] - 2/len(H) else -9))
print("chosen", best, flush=True)

# test
zt = np.load(f"{D}/cache/cnn_fulltrain_e40.npz", allow_pickle=True)
pt = list(zt["res"])[0]; ret = M.Retriever(R_tr, F_tr, zt["train_emb"])
TI = predict_items(ret, pt, F_te)
Xt = np.array([feats(it) for it in TI])
if best == "none": tth = Xt[:, 0]
elif best == "radius_ratio": tth = Xt[:, 0] * Xt[:, 1]
else:
    y = yth if best == "gbr_abs" else np.where(Xh[:, 0] > 0.05, yth / np.maximum(Xh[:, 0], 0.05), 1.0)
    g = GradientBoostingRegressor(random_state=0, n_estimators=200, max_depth=3, learning_rate=0.05).fit(Xh, y)
    tth = g.predict(Xt) * (1 if best == "gbr_abs" else Xt[:, 0])
P_corr = [apply(it["p"], t) if best != "none" else it["p"] for it, t in zip(TI, tth)]
# Direct from shipped zip
with zipfile.ZipFile(f"{D}/predictions/AI-AtomGen-cnn_retrieval-c2db_stem-test-rmse.csv.zip") as zz:
    df = pd.read_csv(io.BytesIO(zz.read(zz.namelist()[0])))
T = [Structure.from_str(t.replace("\\n", "\n"), fmt="poscar") for t in df["target"]]
Pd = [Structure.from_str(p.replace("\\n", "\n"), fmt="poscar") for p in df["prediction"]]
# sanity: rebuilt Direct == shipped
same = sum(np.allclose(Structure.from_str(rec_to_poscar(it["p"], "x"), fmt="poscar").lattice.abc, s.lattice.abc, atol=1e-4) for it, s in zip(TI, Pd))
print("rebuilt direct lattice identical:", same, "/", len(Pd), flush=True)
esc = lambda s: s.replace("\n", "\\n")
Pcorr_s = [Structure.from_str(rec_to_poscar(p, i), fmt="poscar") for p, i in zip(P_corr, df["id"])]
def summ(P):
    o = [score(p, t) for p, t in zip(P, T)]
    m = np.array([x[0] for x in o]); r = np.array([x[1] for x in o])
    ae = np.mean([abs(p.lattice.a - t.lattice.a) for p, t in zip(P, T)])
    return m, r, dict(mae_a_A=float(ae), match_rate=float(m.mean()), n_matched=int(m.sum()),
        rmsd_A_mean_matched=float(np.nanmean(r[m])), rmsd_A_median_matched=float(np.nanmedian(r[m])),
        **{"frac_all_matched_and_below_0.1A": float(np.mean(m & (np.nan_to_num(r, nan=9) < 0.1)))})
md, rd, sd = summ(Pd); print("direct", sd, flush=True)
mp_, rp, sp = summ(Pcorr_s); print("thickness_corrected", sp, flush=True)
both = md & mp_
res = {"metric_definition": "pymatgen StructureMatcher() defaults; match = fit and get_rms_dist not None; RMSD A = get_rms_dist[0]*(V_target/N_target)^(1/3), mean/median over matched; MAE a = mean |a_pred-a_target| (same logic as deliverable/extra_metrics.py)",
 "n_test": len(T), "direct": sd, "thickness_corrected": sp,
 "common_matched": dict(n=int(both.sum()), direct_mean=float(rd[both].mean()), corrected_mean=float(rp[both].mean())),
 "holdout": dict(n=len(H), direct_rmsd_mean=hold["none"]["rmsd_mean"], corrected_rmsd_mean=hold[best]["rmsd_mean"],
    direct_match_rate=hold["none"]["match_rate"], corrected_match_rate=hold[best]["match_rate"], config_chosen=best,
    candidates_tried={k: {kk: v[kk] for kk in ("match_rate", "rmsd_mean", "thick_mae")} for k, v in hold.items()},
    selection_rule="lowest hold-out mean RMSD A among candidates losing <=2 matches vs none; GBR scored by 5-fold CV inside hold-out, final GBR refit on all hold-out pairs"),
 "selection_on_test": False,
 "notes": f"Direct retrieval rebuilt from caches with W={W}, c_mode={CMODE}; rebuilt lattice identical to shipped for {same}/{len(Pd)}. Thickness = max-min of unwrapped Cartesian z about c/2; layers thinner than 0.05 A left unchanged."}
json.dump(res, open(f"{D}/results/thickness_correction.json", "w"), indent=2)
pd.DataFrame(dict(id=df["id"], match_direct=md, rmsd_direct=rd, match_corrected=mp_, rmsd_corrected=rp,
    thickness_template=Xt[:, 0], thickness_pred=tth, thickness_true=[thick(r) for r in R_te])).to_csv(f"{D}/results/thickness_correction_per_sample.csv", index=False)
rows = pd.DataFrame(dict(id=df["id"], target=df["target"], prediction=[esc(rec_to_poscar(p, i)) for p, i in zip(P_corr, df["id"])]))
with zipfile.ZipFile(f"{D}/predictions/AI-AtomGen-cnn_retrieval_thickness-c2db_stem-test-rmse.csv.zip", "w", zipfile.ZIP_DEFLATED) as zf:
    zf.writestr("AI-AtomGen-cnn_retrieval_thickness-c2db_stem-test-rmse.csv", rows.to_csv(index=False))
print("done")
