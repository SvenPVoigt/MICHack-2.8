---
title: "2D crystal structure from simulated STEM images (MIC Hackathon challenge 2.8)"
author: "Maximal Intelligence"
---

**Challenge** (posed by Kamal Choudhary, Johns Hopkins University): predict the full 2D crystal structure (lattice, atom types, fractional coordinates) of C2DB materials from simulated 256×256 STEM images (Hugging Face `knc6/microscopygpt-c2db-stem`, train 3,155 / test 352). Targets: MAE(a) < 0.3 Å and RMSD < 0.1 Å.

**Approach.** Input is the image plus the reduced chemical formula that the dataset gives with every image.

1. A ResNet-34 CNN (ImageNet-pretrained, fine-tuned on the train split) takes the image and a formula descriptor. It predicts the lattice (a, b, c, γ) and the number of formula units per cell, and outputs an image embedding.
2. We retrieve the best-scoring training structure as a template, substitute its elements to match the formula, and rescale it to the predicted lattice.
3. We rescale the template's layer thickness by the ratio of mean atomic radii between the given formula and the template's formula.

A full retrain takes about 3.5 min on one RTX 4090.

![](figures/model_schematic.png){width=70%}

**Result.** Evaluated against the C2DB reference structures on the official 352-image test split (simulated images; no experimental data).

| Metric | Ours | Formula-only baseline | Target |
|---|---|---|---|
| MAE a | **0.114 Å** | 0.608 Å | < 0.3 Å: **met** |
| Structures matched (pymatgen StructureMatcher) | **318 of 352 (0.903)** | 0.349 | – |
| RMSD over matched, mean / median | **0.145 / 0.092 Å** | – | < 0.1 Å: **mean not met** |

RMSD is pymatgen's normalised RMS distance × (V/N)^(1/3) over matched structures; the organisers give no definition.

**Why the mean RMSD misses 0.1 Å.** The lattice and the in-plane arrangement are recovered; the atom heights are not. We tested each possible cause by replacing one part of the prediction with the true value (analysis only; these runs use the test answers and are not results):

| Replaced by the true value | Mean RMSD (Å) | Median (Å) |
|---|---|---|
| Nothing, steps 1–2 only | 0.156 | 0.100 |
| Lattice | 0.159 | 0.099 |
| Layer thickness | **0.081** | 0.039 |
| Template (best one in the training set) | 0.033 | 0.017 |

- **Lattice error is not the cause.** A perfect lattice changes nothing.
- **Layer thickness is the main cause.** With the true thickness the target is met, and about 85 % of the squared atom displacement is out of plane (approximate split). The copied templates are off by 0.42 Å in thickness on average (train hold-out); our step 3 only reduces this to 0.36 Å, which is why it gains 0.012 Å and not 0.075 Å.
- **A suitable template almost always exists.** For 93 % of test structures some training structure lies within 0.1 Å, but our retrieval picks the best one in only 11 % of cases.

Our interpretation, not tested: a top-view image carries the in-plane positions directly but the heights only weakly, through contrast, so heights have to come from chemistry or from a better template choice.

**Next step.** A thickness regressor fitted on formula features did not beat the simple radius rule. Untested: predicting thickness from the image with its own network output, and using thickness in the retrieval score.

**Limits.** Retrieval cannot produce a structure type absent from the training set. Without the formula, lattice c degrades and elements are not predicted. Results are for simulated images only.

*Code MIT; dataset from Hugging Face `knc6/microscopygpt-c2db-stem`. Developed with AI coding agents (Claude and GPT models) under human direction and reviewed by independent agent reviewers.*
