# Submission checklist: challenge 2.8 (Maximal Intelligence)

## Paste into the form
- **Title:** 2D crystal structure from simulated STEM images: CNN + template retrieval (challenge 2.8)
- **Short description:** A ResNet-34 CNN takes each STEM image plus the reduced formula given in the dataset prompt. It predicts the lattice, retrieves a training template and substitutes its elements. Results on the official 352-image test set (real ground truth = C2DB reference structures for simulated images; fine-tuned on train only): MAE a 0.114 Å (target < 0.3 Å met) and StructureMatcher.fit match rate 0.898. The RMSD target (< 0.1 Å) is **not met**: mean 0.156 Å and median 0.0997 Å over the 316 matched structures; 44.9 % of all test structures match with RMSD < 0.1 Å. Inputs are image + formula, not the image alone.
- **Summary PDF:** `SUMMARY.pdf` (2 pages)
- **Video:** `video/video.mp4` (119 s, silent captioned slides). `video/script.md` holds narration you can record over it.
- **Prediction file:** `predictions/AI-AtomGen-cnn_retrieval-c2db_stem-test-rmse.csv.zip` (352 rows; there is no official C2DB-STEM leaderboard benchmark, and `c2db_stem` is our own label)

## Links you still have to create
- [ ] Public GitHub repo (or ZIP) of this folder, then paste the commit link
- [ ] Upload the video (YouTube or Drive) and paste the link
- [ ] Optionally record narration from `video/script.md`

## Confirm before submitting
- [ ] Replace `Maximal Intelligence` in this file, LICENSE, README.md, SUMMARY.md (then rebuild the PDF), and video/slides.json (then rebuild the video)
- [ ] Confirm the MIT licence and its holder
- [ ] Dataset licence: not stated in the downloaded dataset card. Check the Hugging Face page.
- [ ] `Dockerfile`: built and run (CPU, cached path, identical results). `environment.yml`: the environment creates, but `run.sh` then exited 139 (segfault) in our test. Say so if asked; decide whether to ship `environment.yml` at all.
- [ ] Image-only CNN ablation (`results/ablation_image_only.json`): MAE a 0.168 Å from the image alone (real ground truth, 352 test images); no structure is assembled without the formula. Decide whether "image + given formula" is acceptable to the organisers as "directly from STEM images".

## Expected-output items
| Item | Status |
|---|---|
| Predictions for all 352 test images, csv.zip | done (AtomGen-style; not validated by leaderboard scripts; no official benchmark) |
| Full script + reproducible run script | done (`run.sh`, `DATA_DIR`) |
| Dockerfile / env.yml | Dockerfile built and run (CPU, cached path); GPU training in the container untested. env.yml creates but the run crashed (segfault): not working |
| MAE a < 0.3 Å | met (0.114 Å) |
| RMSD < 0.1 Å | **not met** under either of two definitions (mean 0.156 Å and 0.164 Å over matched) |
| Forward STEM simulation check (encouraged) | not done |
