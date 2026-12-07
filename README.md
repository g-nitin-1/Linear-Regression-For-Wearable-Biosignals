# Linear Regression for Wearable Biosignals

This project estimates heart rate from 10-second wearable-sensor windows and glucose from five-minute windows. It compares ordinary least squares, regularization, and signal feature engineering, with separate validation protocols for known and unseen participants.

## Code and methods

| Script | What it does |
| --- | --- |
| [`part_a.py`](part_a.py) | Fits ordinary least squares with an intercept using the normal equations. Writes predictions and weights as text. |
| [`part_b.py`](part_b.py) | Picks a ridge penalty using five contiguous validation folds. Refits on all training rows and writes predictions, weights, the selected penalty, and validation errors. |
| [`part_c.py`](part_c.py) | Summarizes pulse, motion, and electrodermal activity, then compares ridge, lasso, and elastic net by cross-validation. Writes one heart-rate prediction per test row. |
| [`part_d.py`](part_d.py) | Builds glucose features from signal distributions, rhythms, spectra, and sensor interactions. Fits preprocessing on training data and uses subject-grouped validation for cross-subject evaluation. |

## Run the project

Install dependencies with `python -m pip install numpy pandas scipy scikit-learn` and supply compatible data separately.

Parts A–C read CSVs. The training CSV includes the target column `hr`, and the test CSV contains the same feature columns in the same order. Part A requires a full-rank design matrix. Part B reads a bracketed list of five strictly increasing fold endpoints, with the last equal to the training row count, and a file of nonnegative penalties, one per line. Part C expects ten consecutive one-second blocks per row, each containing 96 accelerometer values (32 per axis), 64 blood volume pulse values, and four electrodermal activity values.

~~~bash
mkdir -p outputs
python part_a.py data/train.csv data/test.csv outputs/ols_predictions.txt outputs/ols_weights.txt
python part_b.py data/train.csv data/test.csv data/folds.txt data/lambdas.txt \
  outputs/ridge_predictions.txt outputs/ridge_weights.txt outputs/best_lambda.txt outputs/cv_errors.txt
python part_c.py data/raw_train.csv data/raw_test.csv outputs/hr_predictions.txt
~~~

Part D reads `.npz` archives directly inside each input directory in filename order. Each needs aligned arrays for `subject_id`, `e4_bvp`, `e4_hr`, `e4_eda`, `e4_temp`, `zephyr_ecg`, `zephyr_breathing`, `e4_acc`, and `zephyr_acc`. Training archives also need `glucose`. Use the same protocol for both commands. `d1` is random within-subject, `d2` is temporal within-subject, and `d3` is cross-subject.

~~~bash
python part_d.py train d3 data/glucose_train outputs/glucose_model.pkl
python part_d.py feature d3 data/glucose_test outputs/glucose_model.pkl outputs/glucose_features.npy
~~~

The training command saves the model and preprocessing state. The feature command reuses that state to export a test matrix for scoring with the saved coefficients and intercept.

## Results

On local validation, the heart-rate feature model achieved normalized MAE of **0.638** and normalized MSE of **0.505**, compared with **0.979** and **1.016** for a training-median baseline. Cross-subject glucose prediction remained harder, with normalized MAE of **1.009** and normalized MSE of **1.131**. The [project report](report.pdf) details the features, validation protocols, and baseline comparisons.
