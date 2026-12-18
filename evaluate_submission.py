"""Recompute MAE(a) and the StructureMatcher.fit match rate from a leaderboard csv.zip alone.

Usage: python evaluate_submission.py [predictions/AI-AtomGen-cnn_retrieval-c2db_stem-test-rmse.csv.zip]
Needs pymatgen (installed into ./_pkgs by run.sh). 'a' is the length of the first POSCAR lattice vector.
"""
import os, sys, zipfile, io
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "_pkgs"))
import numpy as np
import pandas as pd
from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher

path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    HERE, "predictions", "AI-AtomGen-cnn_retrieval-c2db_stem-test-rmse.csv.zip")
with zipfile.ZipFile(path) as z:
    df = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])))
sm = StructureMatcher()
err, ok = [], []
for t, p in zip(df["target"], df["prediction"]):
    st = Structure.from_str(t.replace("\\n", "\n"), fmt="poscar")
    sp = Structure.from_str(p.replace("\\n", "\n"), fmt="poscar")
    err.append(abs(st.lattice.a - sp.lattice.a))
    ok.append(sm.fit(sp, st))
print(f"rows {len(df)}  columns {list(df.columns)}")
print(f"MAE a = {np.mean(err):.4f} A   StructureMatcher.fit match rate = {np.mean(ok):.4f}")
