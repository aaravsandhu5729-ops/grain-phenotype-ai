# Model and benchmark card

**Version:** initial research prototype. **Task:** three-class classification of wheat-kernel numeric morphology on the UCI Seeds data.

## Intended use

Hypothesis testing and portfolio demonstration of an independent measurement/model-evaluation workflow. Not dependable for seed certification, grading, food safety, commercial purchasing, or automatic reject decisions.

## Experiment design

- 126 training rows, 42 calibration rows, 42 frozen test rows, equally stratified per class.
- Three fixed classifiers: standardised nearest centroid, standardised regularised logistic regression, random forest with 250 trees, max depth 5 and min leaf size 2.
- Predeclared tie-break favors logistic regression. Candidate model selection uses calibration accuracy only, with no retraining on the calibration partition.
- Standardisation and class-centroid fit are training-only. The calibrated gate uses the validation distance quantile and confidence grid. It fails closed if empirical accuracy/coverage targets are not achieved.
- The selected confidence threshold was zero, so this version is effectively a distance-only gate. Its accepted accuracy decreased under both perturbations.
- Labels are the source's numeric class identifiers. The raw data file is unchanged and integrity checked.

## Supported conclusions

The three model variants were accurate on this one frozen sample-level hold-out. The simpler baseline was competitive with the selected more complex model. Calibration results did not translate perfectly to test and the failed stress tests demonstrate a need for independent instrument validation. No larger commercial claims can be drawn.

## Falsification and follow-up

Test against fresh, labelled kernels from separately identified varieties and traceable lots, collected on a second independently calibrated imaging device. Reserve complete lots/devices as groups and predeclare sample sizes, acceptable wrong-accept risk, reviewer workload, inspection time and a cheaper non-ML baseline. Test unknown-variety rejection and real sensor transfer separately. Do not deploy the existing gate to make commercial decisions. The confidence scores are not calibrated probabilities of correctness.

## Privacy, provenance and responsibility

The experiment uses public CC BY 4.0 nonclinical data only. No collection hardware, proprietary production data, confidential patient data, lab manipulation or real-world intervention was performed. Synthetic scale perturbations are not observations.
