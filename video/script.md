# Video script

## Slide 1: 2D crystal structures from simulated STEM images (12 s)

This is our solution to challenge 2.8: predicting full 2D crystal structures from simulated STEM images of C2DB materials. We train on the 3,155 training images and score on the 352 official test images.

## Slide 2: Inputs: image plus given formula (11 s)

To be clear about inputs: our model uses the image and the reduced chemical formula given in each sample's question text. That is the official prompt, but it means we do not claim prediction from the image alone.

## Slide 3: Method: CNN + retrieval + thickness rescaling (18 s)

A ResNet-34 takes the image and the given formula and predicts the lattice. We then retrieve the closest training structure as a template, substitute its elements and rescale it to the predicted lattice. Finally we rescale the template's layer thickness by the ratio of mean atomic radii.

## Slide 4: Results on the official 352-image test set (20 s)

Scored against the C2DB reference structures of the official test split, which are simulated images, the lattice error for a is 0.114 Angstrom, well under the target, against 0.608 from the formula alone. 318 of 352 structures match. The RMSD target is not met on the mean: 0.145 Angstrom over matched structures, with a median of 0.092.

## Slide 5: Why the mean RMSD misses 0.1 Å (30 s)

Why is the target missed? We replaced one part of the prediction at a time by its true value. This is analysis only and uses the test answers. A perfect lattice changes nothing, so lattice error is not the cause. With the true layer thickness the mean falls to 0.081 Angstrom, and the target is met. So the atom heights are the problem. The copied templates are off by 0.42 Angstrom in thickness, and our rescaling only reduces that to 0.36. A suitable template exists in the training set for 93 percent of test structures, but our retrieval picks the best one in only 11 percent of cases.

## Slide 6: Limits and next step (16 s)

Retrieval cannot invent new structure types, and the method relies on the given formula for the elements and for lattice c. All results are for simulated images. The untested next step is to predict the layer thickness from the image and use it when choosing the template.

## Slide 7: Deliverables (9 s)

We deliver the prediction file, the full code with a run script, and a Dockerfile.

