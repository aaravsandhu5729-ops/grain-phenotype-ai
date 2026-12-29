# Grain Phenotype AI

**An agricultural-biotechnology machine-learning benchmark for interpreting grain morphology, auditing model confidence, and investigating measurement drift.**

This is an AI-assisted, reproducible research portfolio prototype. It is not a commercial product, an instrument calibration certificate, a cultivar authentication system, or a claim of real-world field performance.

![Benchmark results](results/benchmark.svg)

## Research question

Can simple classifiers distinguish three wheat-variety labels from seven geometric traits extracted from soft X-ray images? Does the answer remain reliable if the measurement scale changes?

The practical motivation is to distinguish a classifier that works on an existing dataset from one that deserves further evaluation on another device or production lot. The review gate combines probability-based confidence and distance from training-distribution centroids. The experiment tests whether that gate actually catches mistakes; it does not assume it will.

## Reproduce

Tested on Python 3.12.16. Installation needs network access to the package registry; the benchmark itself is offline. No account, GPU, API key, or paid service is required.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python benchmark.py
python -m unittest discover -s tests -v
```

For a separate run without overwriting the committed outputs:

```bash
python benchmark.py --outdir results/reproduction
```

The default seed is 2026. The input checksum is enforced by the loader. Versions of NumPy, scikit-learn, SciPy, joblib, and threadpoolctl are pinned. True bitwise reproducibility across platforms and BLAS builds is not guaranteed.

## Dataset

The [UCI Seeds dataset](https://archive.ics.uci.edu/dataset/236/seeds) contains 210 grain kernels, 70 for each of three wheat varieties (Kama, Rosa, Canadian). Seven numerical traits were derived from soft X-ray imaging of samples studied at the Institute of Agrophysics, Polish Academy of Sciences. The raw source file is included unmodified, with its CC BY 4.0 attribution in [data/README.md](data/README.md). The program deliberately uses the source's numeric labels rather than guessing the mapping of variety names to integers.

No raw X-ray images, farmer/patient data, lot identifiers, harvester metadata, or device calibration records are included. This is a tabular-feature benchmark, not an image recognition model.

## Protocol

1. Verify file checksum, shape, class counts, positive physical measurements, finite values, compactness consistency and exact feature-row uniqueness.
2. Create a stratified, disjoint split: 126 training, 42 calibration, 42 frozen test kernels. Preprocessing, centroids and model fitting use training data only.
3. Compare standardised nearest-centroid (simple baseline), regularised logistic regression and a shallow random forest with 250 trees. Hyperparameters are fixed, not optimised on the test partition.
4. Select a probability-producing model on calibration accuracy only. The distance cutoff is the empirical 95th percentile of calibration distances; choose the lowest confidence threshold on a predeclared grid that achieves at least 90% accepted accuracy and 60% coverage on calibration, maximising coverage. If no threshold meets the target, route every item to review.
5. Report frozen test accuracy, balanced accuracy, macro-F1, confusion matrices and nominal 95% Wilson intervals (conditional on independent observations). Evaluate the selected model and unchanged gate on original features plus two **synthetic** scale perturbations.

![Protocol](docs/protocol.svg)

## Actual default-seed results

| Model | Held-out correct | Accuracy | Macro-F1 | Nominal 95% interval |
|---|---:|---:|---:|---:|
| Nearest centroid (baseline) | 40 / 42 | 95.2% | 95.2% | 84.2–98.7% |
| Logistic regression | 41 / 42 | 97.6% | 97.6% | 87.7–99.6% |
| Random forest | 39 / 42 | 92.9% | 92.8% | 81.0–97.5% |

The random forest was selected on **calibration** (37/42 correct versus logistic regression 36/42), yet logistic regression scored higher on test. Do not retrospectively call the best test model a prospectively validated winner. With 42 test observations, every additional correct prediction changes accuracy by approximately 2.4 percentage points. The overlapping intervals do not establish superiority.

### Stress test: the review gate is insufficient

A synthetic measurement-scale error multiplies area by the square of the scale factor, and perimeter, length, width and groove length by the scale factor. Compactness is invariant; asymmetry is held unchanged because the source does not specify its unit. Labels remain unchanged. This is a controlled mathematical perturbation, not real instrument drift.

| Scenario | Accepted | Wrong accepted | Accuracy among accepted | Accuracy before the gate |
|---|---:|---:|---:|---:|
| Original test | 42/42 | 3 | 92.9% | 92.9% |
| +10% scale | 31/42 | 18 | 41.9% | 52.4% |
| +25% scale | 14/42 | 14 | 0.0% | 33.3% |

The empirical gate met its calibration target (36/40 accepted correct, 95.2% coverage) at confidence threshold 0.0 and distance cutoff 2.48159. Thus the fitted confidence component was inactive at the chosen operating point; distance rejection alone failed to prevent erroneous acceptances under shift. It did not even improve accepted accuracy under either synthetic perturbation.

**Decision: no-go for operational or cross-instrument deployment.** The model may be useful for studying how measurement calibration affects morphology-derived classifiers. A future study needs independent lots, a separate device, known scale standards, repeated physical measurements, and predetermined acceptance criteria that count wrong accepts rather than just raw model accuracy.

## Outputs

- [metrics.json](results/metrics.json): feature-source checksum, split row indices, model scores, confusion matrices, calibration trials, and gate performance.
- [test_predictions.csv](results/test_predictions.csv): each held-out row ID, synthetic scenario, class, probability score, distance and review/accept decision.
- [benchmark.svg](results/benchmark.svg): generated results graphic.
- [test report](results/tests.txt): eight passing tests including repeat-run equality, input validation, leakage checks, fail-closed gate, invariant geometric scaling and end-to-end output.
- [model/dataset notes](docs/model-card.md): scope, assumptions, failure modes and next validation steps.

## Limitations

The data are small and likely from a narrow sampling workflow. Sample-level stratification cannot establish field-, lot-, harvest-, season- or device-level independence because those identifiers do not exist. Distinct feature vectors do not rule out related kernels. Wilson intervals assume independent Bernoulli outcomes and may be optimistic if observations are correlated. "Confidence" means the maximum predicted class probability; no probability calibration method was applied. The stress gate does not test genuinely unseen classes or sensor transfer. Synthetic perturbations cannot replace measurements on different instruments.

The project is for research and learning. No clinical application, food-safety decision, grading guarantee or buyer-performance claim is intended.

## License and attribution

Original source code and documentation: MIT, see [LICENSE](LICENSE). The included dataset is a separate CC BY 4.0 work; cite Charytanowicz et al. (2010), *Seeds*, UCI Machine Learning Repository, DOI [10.24432/C5H30K](https://doi.org/10.24432/C5H30K). No affiliation with the dataset authors is claimed. This experiment and the documentation were created with AI-assisted development and are offered for independent reproduction and review.
