# 2D crystal structure from simulated STEM images (MIC Hackathon, challenge 2.8)

Team: `Maximal Intelligence`

## Problem
Challenge 2.8, "Atomic structure from STEM images", posed by **Kamal Choudhary (Johns Hopkins University)**. The task: predict the full 2D crystal structure (lattice parameters, atom types, fractional coordinates) from simulated STEM images of 2D materials from C2DB, as in the MicroscopyGPT paper. Train on the train split only. Minimum targets: MAE of lattice parameter a < 0.3 Å, and RMSD < 0.1 Å between predicted and true structures. Expected output: a jarvis-leaderboard AtomGen-style csv.zip, the full script, a Dockerfile or conda env.yml, and a reproducible run script.

## Data
- Dataset: Hugging Face `knc6/microscopygpt-c2db-stem`, <https://huggingface.co/datasets/knc6/microscopygpt-c2db-stem>. 3,507 STEM images (256×256) with structures as text; official split train 3,155 / test 352.
- Licence: not stated in the dataset card we downloaded. Check the Hugging Face page before redistributing.
- The data are not included here. Download the two parquet files (`train-00000-of-00001.parquet`, `test-00000-of-00001.parquet`) and either put them in `./data/huggingface_microscopygpt-c2db-stem/data/` or set `DATA_DIR` to their folder.

## Inputs used: image + given formula (not image only)
The model takes the STEM image **plus the reduced chemical formula** from each sample's question text. That formula is part of the dataset's official prompt (`messages[0]` user text, present in all 352 test rows; MicroscopyGPT gets the same input). The challenge says "directly from STEM images", so we do **not** claim image-only prediction. The sample `id` is not used.

## Method
1. ResNet-34 CNN (timm), with a formula descriptor as an extra input, regresses a, b, c and classifies the in-plane angle γ and the cell multiplicity Z (formula units per cell: 1, 2 or 4). The backbone starts from ImageNet weights; only the C2DB fine-tuning uses the train split. It also produces an image embedding.
2. Retrieval: pick the training structure with the best combined score. The weights chosen on the hold-out use three terms: image-embedding distance (6), Z (0.5) and chemical similarity of the substitution (0.5); the lattice and γ-class terms got weight 0, so γ comes from the template. Its prototype is reused, the elements are substituted to match the given formula, and the lattice is rescaled to the predicted a, b, c.
3. The retrieval weights and the c-axis mode were tuned on a 15 % hold-out of train (473 images). The final CNN is trained on the full train split, and test ground truth is used only for scoring.

![schematic](figures/model_schematic.png)

## Results
**Evaluated on: real ground truth = reference structures from C2DB (the dataset's official answers) for simulated STEM images; no experimental data; official 352-image test split; fine-tuned on the train split only (ImageNet-pretrained backbone)** (`results/results.json`, key `test`).

| Metric | Value | Target | Status |
|---|---|---|---|
| MAE lattice a | **0.114 Å** | < 0.3 Å | met |
| MAE b / c | 0.123 Å / 0.248 Å | – | |
| StructureMatcher.fit match rate (ltol 0.2, stol 0.3, angle 5°) | **0.898** | – | |
| RMSD, mean over the 316 matched structures | **0.156 Å** | < 0.1 Å | **not met** |
| RMSD, median over matched | 0.0997 Å | | |
| Fraction of ALL test structures matched with RMSD < 0.1 Å | 44.9 % | | |
| Unmatched (no RMSD) | 10.2 % | | |
| Exact composition / atom count | 0.974 | | |

**The RMSD target is not met.** RMSD is computed only over matched structures. The organisers give no RMSD definition. Ours is pymatgen StructureMatcher's normalised RMS (after its volume-normalised alignment) × (V_target/N_target)^(1/3), averaged over the 316 of 352 matched structures. The conversion uses the target cell volume, so the Å value is accurate only to the (few-percent) volume mismatch between prediction and target. A second, stricter definition is reported below. The median being just under 0.1 Å does not mean the target is met.

The match rate is computed with `StructureMatcher().fit` (default tolerances, including the stol cut).

### Final method: layer-thickness rescaling (`thickness_correction.py`)

After retrieval, each template's layer thickness is rescaled by the ratio of mean atomic radii (given formula / template formula). The rule has no fitted parameter and was chosen on the 15 % train hold-out. On the test split: 318 of 352 matched (0.903), RMSD mean / median 0.145 / 0.092 Å, MAE a unchanged at 0.114 Å (`results/thickness_correction.json`, predictions in `predictions/AI-AtomGen-cnn_retrieval_thickness-c2db_stem-test-rmse.csv.zip`). The other tables in this README describe the method without this step.

### Why the mean RMSD misses 0.1 Å (`diagnose_rmsd.py`)

Each row replaces one part of the prediction (without the thickness step) by its true value. These runs use the test answers and are analysis only.

| Replaced by the true value | Matched | RMSD mean / median (Å) |
|---|---|---|
| Nothing | 316 | 0.156 / 0.100 |
| Lattice (a, b, c, γ) | 323 | 0.159 / 0.099 |
| Layer thickness | 319 | 0.081 / 0.039 |
| Lattice and layer thickness | 326 | 0.076 / 0.029 |
| Template: best training structure with the same anonymous formula and atom count | 349 | 0.033 / 0.017 |

Lattice error is not the cause. Layer thickness is: about 85 % of the squared displacement of matched structures is out of plane (approximate split; in-plane-only RMSD 0.040 Å, out-of-plane-only 0.139 Å), and the copied templates are off by 0.42 Å on average on the train hold-out, and the radius rule only reduces this to 0.36 Å. A training structure within 0.1 Å exists for 93 % of test structures, but retrieval picks the best one in 11 % of cases. The worst tenth of matched structures carry 37 % of the summed error. Numbers: `results/rmsd_diagnosis.json`.

### Input ablation (Evaluated on: real ground truth, 352 test images)
| Variant | Inputs | MAE a (Å) | Match rate |
|---|---|---|---|
| Formula-only prior | formula, no image | 0.608 | 0.349 |
| FFT nearest neighbour | image, no formula | 0.224 | 0 (copies a training structure; wrong element set in all 352 cases) |
| Lattice-only retrieval | image + formula | 0.113 | 0.466 |
| **Full model** | image + formula | 0.114 | **0.898** |

**Image-only CNN** (Evaluated on: real ground truth, 352 test images; `results/ablation_image_only.json`, script `ablation_image_only.py`). The same ResNet-34 was retrained once with the formula descriptor zeroed (40 epochs, seed 0, no tuning), so it sees the image only:

| CNN regression head | MAE a (Å) | MAE b (Å) | MAE c (Å) | gamma-class acc. | Z-class acc. |
|---|---|---|---|---|---|
| Image only | 0.168 | 0.144 | 0.632 | 0.824 | 0.872 |
| Image + formula | 0.115 | 0.126 | 0.248 | 0.855 | 0.966 |

The two CNN rows are the only controlled input comparison (same network, formula masked or not); the rows of the table above differ in method as well as input. The image alone meets the lattice-a target (< 0.3 Å); the formula mainly improves c and Z. The masked CNN has no element head and assembles no structure, so it has no match rate; we did not test whether elements can be inferred from image intensities. The headline match rate and RMSD are conditional on the given formula.

![parity](figures/model_parity_abc.png)

Further figures: `figures/model_examples.png`, `figures/model_match_by_class.png`.

### RMSD under two definitions, and with near-duplicates removed
(Evaluated on: real ground truth = C2DB reference structures for simulated images; computed from the shipped csv.zip by `extra_metrics.py`; `results/extra_metrics.json`.)

The organisers give no RMSD definition, so we report two. **Neither meets the < 0.1 Å target on average.**
- **Definition A (headline, as in `results.json`):** pymatgen `StructureMatcher` RMS after its volume-normalised alignment, converted to Å with (V_target/N_target)^(1/3). Lattice-size error is removed. `StructureMatcher(scale=False)` gives almost the same aggregates on this submission (mean 0.15644 Å, median 0.09972 Å, same 316 matches; single pairs differ by up to about 0.001 Å, reviewer's recomputation), so it is not an independent definition.
- **Definition B (alternative, a diagnostic):** Cartesian RMSD with each structure in its own lattice (prediction mapped to the target setting with `get_s2_like_s1`, atoms paired per species, rigid shift removed), so lattice-size error counts. B has a higher mean than A on this split but is not uniformly stricter (it is smaller than A for 125 of 316 matches). It depends on the origin and wrapping convention of the supplied cells: the independent reviewer found that shifting both structures by (0.5, 0.5, 0) changes the mean to 0.1638 Å and the number below 0.1 Å from 149 to 147. Treat B as a rough cross-check, not a canonical metric.

28 of the 352 test structures match at least one training structure under default `StructureMatcher().fit(test, train)` (near-duplicates; the count depends on argument order: 26 with the arguments swapped, 31 in either direction, reviewer's recomputation). The table gives the headline metrics with and without them.

| Test subset | n | MAE a (Å) | Match rate | RMSD A mean / median (Å), matched | matched and RMSD A < 0.1 Å (of all) | RMSD B mean / median (Å), matched | matched and RMSD B < 0.1 Å (of all) |
|---|---|---|---|---|---|---|---|
| All test (headline) | 352 | 0.114 | 0.898 | 0.156 / 0.100 | 44.9 % | 0.164 / 0.105 | 42.3 % |
| Without the 28 near-duplicates | 324 | 0.108 | 0.904 | 0.159 / 0.100 | 44.8 % | 0.167 / 0.106 | 42.0 % |
| The 28 near-duplicates only | 28 | 0.183 | 0.821 | 0.126 / 0.091 | 46.4 % | 0.131 / 0.093 | 46.4 % |

Removing the near-duplicates slightly improves match rate (0.898 → 0.904) and MAE a, and slightly worsens RMSD: the RMSD A median moves from 0.0997 to 0.1004 Å, i.e. above 0.1 Å, and the fractions below 0.1 Å drop. The headline is not carried by the near-duplicates. With n = 28 the near-duplicate row is noisy.

### Reproducibility checks run for this deliverable
(`results/reproducibility.json`; all on the official 352-image test split.)

| Check | Outcome |
|---|---|
| `docker build` of the shipped `Dockerfile`, then `bash run.sh` in the container (CPU only, `cache/` used) | **works**: exit 0, test block of `results.json` identical to `results/results.json`. GPU training inside the container was not exercised (no GPU container runtime on the test host). |
| `conda env create -f environment.yml` in a miniconda container, then `bash run.sh` | **environment creates, pipeline crashes**: exit code 139 (segmentation fault) after the validation stage, before `results.json` is written. Not diagnosed. Use Docker or a plain venv. |
| Full retrain, seed 0 (`cache/` deleted in a copy of this folder, `bash run.sh`, one RTX 4090, development venv) | CNNs trained in 68 s + 80 s, whole run about 3.5 min; **test metrics identical** to the shipped results in this one repeated run (this does not prove identical weights or determinism elsewhere) (match rate 0.898, MAE a 0.114 Å, RMSD A mean 0.156 Å). |
| Full retrain, seed 1 (`SEED=1`, retrieval weights re-tuned on the train hold-out) | match rate **0.912**, MAE a **0.122 Å**, RMSD A mean / median **0.148 / 0.103 Å**, matched with RMSD A < 0.1 Å: 44.3 % (`results/results_seed1.json`). |

Seed 0 is the reported run and was fixed before seed 1 was run. One extra seed gives a rough spread (match rate +0.014, MAE a +0.008 Å, RMSD A mean -0.009 Å), not a confidence interval. With seed 1 the median RMSD is above 0.1 Å, so the seed-0 median of 0.0997 Å must not be read as meeting the target.

### Leakage check
Train (3,155) and test (352) share 0 ids, 0 material hashes and 0 exactly identical structure texts. 195 of the 352 test rows have a reduced formula that also occurs in train (as polymorphs or other cells). The independent reviewer additionally reports that 28 of the 352 test structures match at least one training structure under the default `StructureMatcher().fit` tolerance (near-duplicates; recomputed by us, same count), so the test set is not free of near-duplicates of train. The retrieval weights and c-mode were tuned on a hold-out taken from train, and test ground truth is used only for scoring and for the `target` column. The developer agent chose the architecture and epoch count over several iterations, and those choices cannot be audited.

## Leaderboard submission file
`predictions/AI-AtomGen-cnn_retrieval-c2db_stem-test-rmse.csv.zip` holds 352 rows with columns `id,target,prediction`. `target` and `prediction` are POSCAR strings with newlines escaped as a literal `\n`. Per-parameter files (`*_a-…-mae.csv.zip` etc.) and the baselines' files sit next to it.
**No official C2DB-STEM AtomGen benchmark exists in jarvis-leaderboard.** `c2db_stem` is our own label. jarvis-tools parses the POSCARs, but the leaderboard's own scripts have **not** validated the file.

## How to run
```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121   # python 3.11, torch 2.5.1+cu121
export DATA_DIR=/path/to/microscopygpt-c2db-stem/data             # folder with the two parquet files
bash run.sh        # installs pymatgen/jarvis-tools --no-deps into ./_pkgs, runs main.py, then make_figures.py
```
- `cache/*.npz` (14 MB) hold the **cached CNN outputs (predictions + embeddings), not weights**. With them, `main.py` runs retrieval and evaluation in about 1 minute. `rm -rf cache` retrains both CNNs (about 3.5 min measured on our RTX 4090).
- `python evaluate_submission.py` recomputes MAE a and the StructureMatcher.fit match rate from the csv.zip alone (it needs `_pkgs`).
- `python -I ablation_image_only.py` retrains the CNN with the formula masked (GPU, 40 epochs) and writes `ablation_image_only.json`; this was run once in the development folder, not re-run inside this folder.
- `Dockerfile`: `docker build -t c2db-stem . && docker run -v /path/to/data:/data c2db-stem` was **built and run** for this deliverable (CPU, cached path). The image contains `cache/`, so retraining in the container needs both `--gpus all` and an empty folder mounted at `/app/cache`; that path is untested. `environment.yml`: the environment creates, but the pipeline **crashed with a segmentation fault** in our test; see "Reproducibility checks".
- `SEED=1 python -I main.py` retrains with another seed. **Run it in a separate copy of this folder**: the CNN cache files are seed-specific, but `predictions/` and `results.json` are overwritten, and `extra_metrics.py` would then read the seed-1 csv.zip. `python -I extra_metrics.py` writes `results/extra_metrics.json`.
- One repeated seed-0 retrain matched the shipped test metrics exactly on the development machine; other hardware or library versions may differ.

### What was re-run for this deliverable
- Re-run: `main.py` from the cached CNN outputs (retrieval, baselines, metrics, csv.zip), with `DATA_DIR` set by environment variable (see the smoke test below), and `evaluate_submission.py` on the csv.zip.
- Second pass: full retraining (seeds 0 and 1) and `make_figures.py` via `run.sh` in a copy of this folder, the Docker build and run, the conda environment test (failed at run time), `extra_metrics.py`. Not re-run: `ablation_image_only.py` inside this folder.

Smoke test (17 Dec 2026), run from inside this folder with `DATA_DIR` set as an environment variable and pymatgen/jarvis-tools provided through a temporary `_pkgs` link (removed afterwards):
- `python -I main.py`, using `cache/`, finished in about 1 min. Its `results.json` `test` block is identical to `results/results.json`, and the CSV contents of every file in `predictions/` are byte-identical to the originals (only the zip timestamps differ). `main.py` writes `results.json` to the top-level folder; the reference copy is `results/results.json`.
- `python -I evaluate_submission.py` reported 352 rows, MAE a = 0.1142 Å and StructureMatcher.fit match rate = 0.8977.

## Limitations
- Retrieval cannot produce a prototype that is absent from train.
- Atomic coordinates are copied from a template of another compound, not measured from the image. Template layer thickness is a likely contributor to the RMSD miss (|thickness error| correlates with RMSD among matches, r = 0.86, but no coordinate-refinement control was run.
- There is no forward STEM simulation or other physics check (the challenge encourages one).
- The dataset gives no pixel calibration, and an FFT fringe-period estimate correlates only weakly with a (r = 0.19). The CNN still recovers a from the image alone (MAE 0.168 Å), but c (0.632 Å) and the elements depend on the given formula.
- Retraining needs a CUDA GPU (bfloat16 autocast) and the ImageNet ResNet-34 weights, which timm downloads on first use. Timed for this deliverable: about 3.5 min for the whole retrain on one RTX 4090.
- `cache/*.npz` now carry a fingerprint of the training images, formulas and labels, the query images and formulas, their order, the epoch count and the seed; `main.py` retrains when it does not match. Changes to the model code, preprocessing, pretrained weights or library versions are not detected: delete `cache/` after editing `model.py`.
- The secondary "strict match" metric in `results.json` searches only origin shifts anchored on a rare-species atom, not the optimal translation, so it slightly under-counts; it is not used in the headline.
- That MicroscopyGPT receives the same formula prompt and that no C2DB-STEM AtomGen benchmark exists are our reading of the dataset and leaderboard, not verified against the paper or the live leaderboard for this deliverable.
- Expected-output items not fully met: the RMSD target (under either definition), an official leaderboard benchmark (none exists), a working conda `environment.yml` (crashes; the Dockerfile works), and GPU training inside the container (untested).

## AI-use disclosure
The solution was developed with AI coding agents (Claude and GPT models) under human direction, and independent agent reviewers reviewed it.

## Acknowledgements
Thanks to Kamal Choudhary for the challenge and the dataset, to the C2DB database, the MicroscopyGPT authors, pymatgen, jarvis-tools, PyTorch and timm.

## Licence
MIT (see `LICENSE`).
