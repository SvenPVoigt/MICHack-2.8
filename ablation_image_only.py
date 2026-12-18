"""Image-only ablation for task 2.8: same CNN and training settings as main.py (40 epochs, seed 0),
but the composition descriptor is replaced by zeros, so the network sees the STEM image only.
One run with fixed settings; nothing is tuned. Test ground truth is used only for scoring.
Writes ablation_image_only.json."""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "_pkgs"))
import numpy as np
import model
from common import load_split, Composition
from model import gamma_class, Z_CLASSES

_orig = model.comp_features
model.comp_features = lambda f: np.zeros_like(_orig(f))   # mask the formula input

ids_tr, X_tr, R_tr, F_tr = load_split("train")
ids_te, X_te, R_te, F_te = load_split("test")
(pt,), _ = model.train_and_predict(X_tr, F_tr, R_tr, [(X_te, F_te)], epochs=int(os.environ.get("EPOCHS", 40)))
abc = pt["abc"]; T = np.array([r["abc"] for r in R_te])
ztrue = [round(len(r["species"]) / Composition(f).reduced_composition.num_atoms) for r, f in zip(R_te, F_te)]
out = {
    "description": "Image-only CNN: identical ResNet-34 pipeline, formula descriptor zeroed in training and inference; "
                   "trained on the full train split (3155), one run, seed 0, no tuning. Lattice regression and class heads only; "
                   "no structure is assembled because the elements are unknown without the formula.",
    "evaluated_on": "real ground truth, official 352-image test split",
    "n_test": len(R_te),
    "mae_a_A": float(np.mean(np.abs(abc[:, 0] - T[:, 0]))),
    "mae_b_A": float(np.mean(np.abs(abc[:, 1] - T[:, 1]))),
    "mae_c_A": float(np.mean(np.abs(abc[:, 2] - T[:, 2]))),
    "gamma_class_acc": float(np.mean(pt["gamma_p"].argmax(1) == [gamma_class(r["angles"][2]) for r in R_te])),
    "z_class_acc": float(np.mean(np.array(Z_CLASSES)[pt["z_p"].argmax(1)] == ztrue)),
    "reference_with_formula_cnn_raw": {"mae_a_A": 0.1146695670756427, "mae_b_A": 0.1262390601364049,
                                       "mae_c_A": 0.24755104866894806, "gamma_class_acc": 0.8551136363636364,
                                       "z_class_acc": 0.9659090909090909, "source": "results.json test.cnn_raw_lattice_regression"},
}
json.dump(out, open(os.path.join(HERE, "ablation_image_only.json"), "w"), indent=2)
print(json.dumps(out, indent=2))
