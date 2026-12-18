"""Task 2.8 - atomic structure from STEM images (C2DB / MicroscopyGPT dataset).

Run:  bash run.sh   (== OMP_NUM_THREADS=4 python -I main.py)

Inputs used for prediction: the STEM image and the reduced chemical formula stated in the
question text (exactly the inputs MicroscopyGPT receives).  The sample `id` (which encodes the
full cell formula) is NOT used.  Test answers are used only for scoring.
"""
import os
import sys
import json
import time
import zipfile
import itertools

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(4)
if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(0.14)

from common import (load_split, evaluate, rec_to_poscar, rec_to_text, anon_key, Composition, Element)
from model import train_and_predict, gamma_class, GAMMA_CLASSES, Z_CLASSES

OUT = HERE
CACHE = os.path.join(OUT, "cache"); os.makedirs(CACHE, exist_ok=True)
PRED = os.path.join(OUT, "predictions"); os.makedirs(PRED, exist_ok=True)
FIG = os.path.join(OUT, "figures"); os.makedirs(FIG, exist_ok=True)
EPOCHS = int(os.environ.get("EPOCHS", 40))
SEED = int(os.environ.get("SEED", 0))   # 0 = the reported run; other seeds get their own cache files


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------- element substitution
def _X(el):
    x = Element(el).X
    return float(x) if x == x else 2.0


def element_mapping(template_rec, formula):
    """Map template species -> target species so that reduced stoichiometries agree.
    Within groups of equal reduced count, elements are paired by electronegativity rank.
    Returns (mapping dict, chemical dissimilarity) or (None, inf)."""
    ct = Composition(" ".join(template_rec["species"])).reduced_composition
    cq = Composition(formula).reduced_composition
    if sorted(int(round(v)) for v in ct.values()) != sorted(int(round(v)) for v in cq.values()):
        return None, np.inf
    if set(e.symbol for e in ct) == set(e.symbol for e in cq) and all(
            abs(ct[e] - cq[e]) < 1e-6 for e in ct):
        return {e.symbol: e.symbol for e in ct}, 0.0
    mp, dis = {}, 0.0
    for cnt in set(int(round(v)) for v in ct.values()):
        a = sorted([e.symbol for e, v in ct.items() if int(round(v)) == cnt], key=lambda s: (_X(s), Element(s).Z))
        b = sorted([e.symbol for e, v in cq.items() if int(round(v)) == cnt], key=lambda s: (_X(s), Element(s).Z))
        for s, t in zip(a, b):
            mp[s] = t
            if s != t:
                es, et = Element(s), Element(t)
                dis += abs(_X(s) - _X(t)) + 0.3 * abs(es.row - et.row) + 0.1 * abs(es.group - et.group) / 3 + 0.5
    return mp, dis / len(mp)


def build(template_rec, mapping, abc=None, c_mode="template"):
    sp = [mapping[s] for s in template_rec["species"]]
    fr = template_rec["frac"].copy()
    t_abc = template_rec["abc"].copy()
    new_abc = t_abc.copy()
    if abc is not None:
        a, b = abc[0], abc[1]
        if abs(t_abc[0] - t_abc[1]) < 1e-6:
            a = b = 0.5 * (a + b)
        new_abc[0], new_abc[1] = a, b
        # Cartesian z offsets from the layer centre (Angstrom)
        zc = (fr[:, 2] - 0.5) * t_abc[2]
        if c_mode.endswith("_iso"):
            # isotropic rescaling of the template: thickness scales with the in-plane lattice change
            zc = zc * np.sqrt(a * b / (t_abc[0] * t_abc[1]))
        if c_mode.startswith("pred"):
            new_abc[2] = abc[2]
        fr[:, 2] = 0.5 + zc / new_abc[2]
    return dict(abc=new_abc, angles=template_rec["angles"].copy(), species=sp, frac=fr)


# ----------------------------------------------------------------------------- template retrieval model
class Retriever:
    def __init__(self, recs, formulas, emb):
        self.recs, self.formulas, self.emb = recs, formulas, emb
        self.by_key = {}
        for i, f in enumerate(formulas):
            self.by_key.setdefault(anon_key(f), []).append(i)
        self.abc = np.stack([r["abc"] for r in recs])
        self.gcls = np.array([gamma_class(r["angles"][2]) for r in recs])
        self.zcls = np.array([Z_CLASSES.index(int(round(len(r["species"]) / Composition(f).reduced_composition.num_atoms)))
                              for r, f in zip(recs, formulas)])
        self._map_cache = {}

    def mapping(self, i, formula):
        k = (i, formula)
        if k not in self._map_cache:
            self._map_cache[k] = element_mapping(self.recs[i], formula)
        return self._map_cache[k]

    def candidates(self, formula):
        return self.by_key.get(anon_key(formula), [])

    def score_terms(self, pred, j, formula):
        cand = np.array(self.candidates(formula))
        lat = np.abs(np.log(self.abc[cand, :2] / pred["abc"][j, :2])).sum(1)
        gam = -np.log(pred["gamma_p"][j, self.gcls[cand]] + 1e-4)
        zz = -np.log(pred["z_p"][j, self.zcls[cand]] + 1e-4)
        emb = 1 - self.emb[cand] @ pred["emb"][j]
        chem = np.array([self.mapping(i, formula)[1] for i in cand])
        return cand, np.stack([lat, gam, zz, emb, chem], 1)

    def predict(self, pred, formulas, w, c_mode="template", topk=1):
        out, chosen = [], []
        for j, f in enumerate(formulas):
            cand, T = self.score_terms(pred, j, f)
            s = T @ np.asarray(w)
            i = cand[np.argmin(s)]
            mp, _ = self.mapping(i, f)
            out.append(build(self.recs[i], mp, pred["abc"][j], c_mode))
            chosen.append(i)
        return out, chosen


# ----------------------------------------------------------------------------- baselines
def baseline_prior(recs_tr, formulas_tr, formulas_q):
    """Baseline 1 (no image): for the anonymous formula (e.g. AB2) take the most common
    prototype (n-atoms, gamma class) among training structures and use its member closest to
    the group's median lattice; elements substituted, lattice = group-mean a, b, c."""
    by = {}
    for i, f in enumerate(formulas_tr):
        by.setdefault(anon_key(f), []).append(i)
    out = []
    for f in formulas_q:
        g = by[anon_key(f)]
        protos = pd.Series([(len(recs_tr[i]["species"]), gamma_class(recs_tr[i]["angles"][2])) for i in g])
        top = protos.value_counts().index[0]
        g2 = [i for i, p in zip(g, protos) if p == top]
        abc = np.stack([recs_tr[i]["abc"] for i in g2])
        med = np.median(abc, 0)
        i = g2[int(np.argmin(np.abs(abc - med).sum(1)))]
        mp, _ = element_mapping(recs_tr[i], f)
        out.append(build(recs_tr[i], mp, abc.mean(0), "template"))
    return out


def fft_features(imgs, n=48):
    feats = []
    for a in imgs:
        x = a.astype(np.float32); x = (x - x.mean()) / (x.std() + 1e-3)
        F = np.abs(np.fft.fftshift(np.fft.fft2(x)))
        c = F[128 - n:128 + n, 128 - n:128 + n]
        feats.append(np.log1p(c).ravel())
    return np.array(feats, np.float32)


def baseline_fft_nn(imgs_tr, recs_tr, imgs_q, ncomp=64):
    """Baseline 2: image-only nearest neighbour (log-|FFT| central 96x96 -> PCA 64, cosine);
    returns the training structure verbatim."""
    from sklearn.decomposition import PCA
    Ftr, Fq = fft_features(imgs_tr), fft_features(imgs_q)
    pca = PCA(ncomp, random_state=0).fit(Ftr)
    A, B = pca.transform(Ftr), pca.transform(Fq)
    A /= np.linalg.norm(A, axis=1, keepdims=True); B /= np.linalg.norm(B, axis=1, keepdims=True)
    nn_idx = (B @ A.T).argmax(1)
    return [dict(recs_tr[i]) for i in nn_idx], nn_idx


# ----------------------------------------------------------------------------- main
def _fingerprint(imgs_tr, f_tr, r_tr, eval_sets):
    """Hash of the exact inputs a cached CNN output belongs to (images, formulas, order, epochs)."""
    import hashlib
    h = hashlib.sha1()
    h.update(np.ascontiguousarray(imgs_tr).tobytes()); h.update("|".join(f_tr).encode())
    for r in r_tr:   # training labels used by the CNN (lattice, angles, number of sites); query answers are never hashed
        h.update(np.asarray(list(r["abc"]) + list(r["angles"]) + [len(r["species"])], np.float64).tobytes())
    for x, f in eval_sets:
        h.update(np.ascontiguousarray(x).tobytes()); h.update("|".join(f).encode())
    h.update(str(EPOCHS).encode())
    if SEED:
        h.update(f"seed{SEED}".encode())
    return h.hexdigest()


def run_cnn(tag, imgs_tr, f_tr, r_tr, eval_sets):
    path = os.path.join(CACHE, f"cnn_{tag}_e{EPOCHS}" + (f"_s{SEED}" if SEED else "") + ".npz")
    fp = _fingerprint(imgs_tr, f_tr, r_tr, eval_sets)
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        if "fingerprint" in z.files and str(z["fingerprint"]) == fp:
            return list(z["res"]), z["train_emb"]
        log(f"  cache {path} does not match the current data/order/epochs (or has no fingerprint): retraining")
    t = time.time()
    res, temb = train_and_predict(imgs_tr, f_tr, r_tr, eval_sets, epochs=EPOCHS, seed=SEED, log=log)
    log(f"  CNN {tag} trained in {time.time() - t:.0f}s")
    np.savez(path, res=np.array(res, dtype=object), train_emb=temb, fingerprint=fp)
    return res, temb


def write_submission(name, ids, preds, trues):
    """jarvis-leaderboard AtomGen style: csv (id,target,prediction) with POSCAR strings whose
    newlines are escaped as literal '\\n', zipped; plus per-lattice-parameter MAE files."""
    def esc(s):
        return s.replace("\n", "\\n")
    rows = pd.DataFrame({"id": ids, "target": [esc(rec_to_poscar(t, i)) for i, t in zip(ids, trues)],
                         "prediction": [esc(rec_to_poscar(p, i)) for i, p in zip(ids, preds)]})
    base = f"AI-AtomGen-{name}-c2db_stem-test-rmse"
    csv = rows.to_csv(index=False)
    with zipfile.ZipFile(os.path.join(PRED, base + ".csv.zip"), "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(base + ".csv", csv)
    for k, nm in enumerate(["a", "b", "c", "alpha", "beta", "gamma"]):
        b2 = f"AI-AtomGen-{name}_{nm}-c2db_stem-test-mae"
        tv = [t["abc"][k] if k < 3 else t["angles"][k - 3] for t in trues]
        pv = [p["abc"][k] if k < 3 else p["angles"][k - 3] for p in preds]
        d = pd.DataFrame({"id": ids, "target": tv, "prediction": pv})
        with zipfile.ZipFile(os.path.join(PRED, b2 + ".csv.zip"), "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(b2 + ".csv", d.to_csv(index=False))
    # also the dataset's own text format (MicroscopyGPT answer style)
    pd.DataFrame({"id": ids, "prediction": [rec_to_text(p) for p in preds]}).to_csv(
        os.path.join(PRED, f"{name}_test_predictions_textformat.csv"), index=False)


def main():
    log("loading data")
    ids_tr, X_tr, R_tr, F_tr = load_split("train")
    ids_te, X_te, R_te, F_te = load_split("test")

    # ---------------- stage A: tune retrieval weights on a validation split carved from train
    rng = np.random.RandomState(0)
    perm = rng.permutation(len(R_tr))
    nval = int(0.15 * len(R_tr))
    va, fi = np.sort(perm[:nval]), np.sort(perm[nval:])
    sub = lambda L, idx: [L[i] for i in idx]
    log(f"stage A: CNN on {len(fi)} train-fit, validate on {len(va)} train-val")
    (pv,), emb_fi = run_cnn("trainfit", X_tr[fi], sub(F_tr, fi), sub(R_tr, fi), [(X_tr[va], sub(F_tr, va))])
    retA = Retriever(sub(R_tr, fi), sub(F_tr, fi), emb_fi)
    Rva, Fva = sub(R_tr, va), sub(F_tr, va)
    grid = []
    for wl, wg, wz, we, wc in itertools.product([0, 2, 5, 10], [0, 0.5, 1], [0, 0.5, 1], [0, 1, 3, 6], [0, 0.5, 1, 2]):
        grid.append((wl, wg, wz, we, wc))
    # fast proxy for tuning: StructureMatcher match rate on validation
    from common import _SM, rec_to_structure
    sm_cache = {}

    def sm_ok(j, i):
        if (j, i) not in sm_cache:
            mp, _ = retA.mapping(i, Fva[j])
            p = build(retA.recs[i], mp, pv["abc"][j], "template")
            sm_cache[(j, i)] = _SM.fit(rec_to_structure(p), rec_to_structure(Rva[j]))
        return sm_cache[(j, i)]

    terms = [retA.score_terms(pv, j, f) for j, f in enumerate(Fva)]
    best = (-1, None)
    for w in grid:
        if sum(w) == 0:
            continue
        hits = 0
        for j, (cand, T) in enumerate(terms):
            hits += sm_ok(j, cand[np.argmin(T @ np.array(w))])
        rate = hits / len(Fva)
        if rate > best[0]:
            best = (rate, w)
    W = best[1]
    log(f"  best weights {W} -> val StructureMatcher rate {best[0]:.3f}")
    mode_res = {}
    for m in ["template", "pred", "template_iso", "pred_iso"]:
        mode_res[m] = evaluate(retA.predict(pv, Fva, W, m)[0], Rva)
        log(f"  val c_mode={m}: {mode_res[m]}")
    score = lambda r: r["structurematcher_match_rate"] + r["strict_match_rate"] - r["structurematcher_mean_rms_norm_matched"]
    c_mode = max(mode_res, key=lambda m: score(mode_res[m]))
    mt = mpred = mode_res[c_mode]
    log(f"  chosen c_mode = {c_mode}")
    val_metrics = {"model": mt if c_mode == "template" else mpred,
                   "baseline1_formula_prior": evaluate(baseline_prior(sub(R_tr, fi), sub(F_tr, fi), Fva), Rva),
                   "baseline2_fft_nn": evaluate(baseline_fft_nn(X_tr[fi], sub(R_tr, fi), X_tr[va])[0], Rva)}

    # ---------------- stage B: retrain on the full train split, predict test
    log("stage B: CNN on full train split")
    (pt,), emb_tr = run_cnn("fulltrain", X_tr, F_tr, R_tr, [(X_te, F_te)])
    ret = Retriever(R_tr, F_tr, emb_tr)
    preds_model, chosen = ret.predict(pt, F_te, W, c_mode)
    preds_b1 = baseline_prior(R_tr, F_tr, F_te)
    preds_b2, nn_idx = baseline_fft_nn(X_tr, R_tr, X_te)
    # ablation: CNN lattice only + retrieval by lattice only (no embedding / chem terms)
    preds_abl, chosen_abl = ret.predict(pt, F_te, (1, 0, 0, 0, 0), c_mode)

    log("evaluating on test (ground truth used only here)")
    res = {}
    rows = {}
    for nm, P in [("model_cnn_retrieval_substitution", preds_model), ("baseline1_formula_prior", preds_b1),
                  ("baseline2_fft_nn", preds_b2), ("ablation_lattice_only_retrieval", preds_abl)]:
        res[nm], rows[nm] = evaluate(P, R_te, return_rows=True)
        log(nm, json.dumps(res[nm]))
    # direct CNN lattice regression (before snapping to template) for reference
    cnn_abc = pt["abc"]
    res["cnn_raw_lattice_regression"] = {
        "mae_a_A": float(np.mean(np.abs(cnn_abc[:, 0] - [r["abc"][0] for r in R_te]))),
        "mae_b_A": float(np.mean(np.abs(cnn_abc[:, 1] - [r["abc"][1] for r in R_te]))),
        "mae_c_A": float(np.mean(np.abs(cnn_abc[:, 2] - [r["abc"][2] for r in R_te]))),
        "gamma_class_acc": float(np.mean(pt["gamma_p"].argmax(1) == [gamma_class(r["angles"][2]) for r in R_te])),
        "z_class_acc": float(np.mean(np.array(Z_CLASSES)[pt["z_p"].argmax(1)] ==
                                     [round(len(r["species"]) / Composition(f).reduced_composition.num_atoms) for r, f in zip(R_te, F_te)])),
    }

    write_submission("cnn_retrieval", list(ids_te.id), preds_model, R_te)
    write_submission("baseline1_prior", list(ids_te.id), preds_b1, R_te)
    write_submission("baseline2_fftnn", list(ids_te.id), preds_b2, R_te)
    per = rows["model_cnn_retrieval_substitution"].copy()
    per.insert(0, "id", list(ids_te.id)); per.insert(1, "formula", F_te)
    per.insert(2, "template_train_id", [ids_tr.id[i] for i in chosen])
    per.to_csv(os.path.join(PRED, "per_sample_metrics_model.csv"), index=False)
    # per-sample metrics of the baselines and the ablation (used by make_figures.py)
    for nm, fn, ch in [("baseline1_formula_prior", "baseline1_prior", None), ("baseline2_fft_nn", "baseline2_fftnn", nn_idx),
                       ("ablation_lattice_only_retrieval", "ablation_lattice_only", chosen_abl)]:
        d = rows[nm].copy()
        d.insert(0, "id", list(ids_te.id)); d.insert(1, "formula", F_te)
        if ch is not None:
            d.insert(2, "template_train_id", [ids_tr.id[i] for i in ch])
        d.to_csv(os.path.join(PRED, f"per_sample_metrics_{fn}.csv"), index=False)

    out = {
        "task": "MICHack 2.8 - atomic structure from STEM images (C2DB, MicroscopyGPT dataset)",
        "split": {"train": len(R_tr), "test": len(R_te),
                  "note": "All numbers under 'test' are on the 352-image official test split; models trained on train only. "
                          "'validation' = 15% hold-out of train (473 images) used for tuning retrieval weights."},
        "inputs_used": "STEM image + reduced chemical formula from the question text (as in MicroscopyGPT). Sample id NOT used.",
        "metric_definitions": {
            "mae_a_A/mae_b_A/mae_c_A": "mean absolute error of lattice lengths, Angstrom",
            "mae_alpha/beta/gamma_deg": "mean absolute error of lattice angles, degrees",
            "composition_exact_acc": "fraction with identical full-cell composition (element counts)",
            "reduced_composition_acc": "fraction with identical reduced formula",
            "element_set_acc": "fraction with identical set of elements",
            "natoms_acc": "fraction with correct number of atoms in the cell",
            "lattice_within_5pct": "all of a,b,c,alpha,beta,gamma within 5% relative error",
            "strict_match_rate": "composition exact AND lattice within 5% AND fractional-coordinate RMS < 0.1 after best origin shift + per-species optimal permutation (periodic)",
            "structurematcher_match_rate": "pymatgen StructureMatcher().fit (ltol=0.2, stol=0.3, angle_tol=5) - JARVIS/CDVAE-style match rate",
            "structurematcher_mean_rms_norm_matched": "mean StructureMatcher rms (normalised by (V/n)^(1/3)) over matched pairs only",
            "structurematcher_mean_rms_A_matched": "same, converted to Angstrom by multiplying with (V_target/n)^(1/3) (Cartesian RMS displacement after StructureMatcher volume-normalised superposition)",
            "structurematcher_median_rms_A_matched": "median of the above",
            "frac_matched_and_rmsd_below_0.1A": "fraction of ALL test samples that are StructureMatcher-matched with RMSD < 0.1 Angstrom (challenge target)",
        },
        "retrieval_weights": {"lattice": W[0], "gamma": W[1], "Z": W[2], "embedding": W[3], "chem": W[4],
                              "c_mode": c_mode, "val_structurematcher_rate": best[0]},
        "test": res,
        "validation": val_metrics,
    }
    with open(os.path.join(OUT, "results.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    log("done (figures: make_figures.py)")


if __name__ == "__main__":
    main()
