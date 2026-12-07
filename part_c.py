#!/usr/bin/env python3
import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNetCV, LassoCV, RidgeCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler


TARGET_COLUMN = "hr"
SAMPLES_PER_BLOCK = 164
BLOCK_COUNT = 10


def read_training_data(path):
    frame = pd.read_csv(path)
    if TARGET_COLUMN not in frame.columns:
        raise ValueError(f"{path} must contain the '{TARGET_COLUMN}' target column")

    feature_columns = [column for column in frame.columns if column != TARGET_COLUMN]
    features = frame[feature_columns].to_numpy(dtype=np.float64)
    targets = frame[TARGET_COLUMN].to_numpy(dtype=np.float64)
    return feature_columns, features, targets


def read_test_data(path, feature_columns):
    frame = pd.read_csv(path)
    if list(frame.columns) != feature_columns:
        raise ValueError("test features must match the training feature columns and order")
    return frame.to_numpy(dtype=np.float64)


def signal_summary(signal):
    differences = np.diff(signal, axis=1)
    block_size = signal.shape[1] // BLOCK_COUNT
    blocks = signal.reshape(signal.shape[0], BLOCK_COUNT, block_size)
    quantiles = np.quantile(signal, (0.1, 0.25, 0.5, 0.75, 0.9), axis=1).T
    time_axis = np.arange(signal.shape[1], dtype=np.float64)
    centered_time = time_axis - time_axis.mean()
    slopes = (signal @ centered_time) / (centered_time @ centered_time)

    return [
        signal.mean(axis=1, keepdims=True),
        signal.std(axis=1, keepdims=True),
        signal.min(axis=1, keepdims=True),
        signal.max(axis=1, keepdims=True),
        np.ptp(signal, axis=1, keepdims=True),
        quantiles,
        np.mean(np.abs(signal), axis=1, keepdims=True),
        np.mean(signal * signal, axis=1, keepdims=True),
        slopes[:, None],
        signal[:, :1],
        signal[:, -1:],
        (signal[:, -1:] - signal[:, :1]),
        np.mean(np.abs(differences), axis=1, keepdims=True),
        differences.std(axis=1, keepdims=True),
        np.max(np.abs(differences), axis=1, keepdims=True),
        blocks.mean(axis=2),
        blocks.std(axis=2),
        np.ptp(blocks, axis=2),
    ]


def bvp_features(bvp):
    feature_parts = signal_summary(bvp)
    centered = bvp - bvp.mean(axis=1, keepdims=True)
    energy = np.sum(centered * centered, axis=1, keepdims=True)

    autocorrelations = []
    for lag in (1, 2, 4, 8, 12, 16, 20, 24, 32, 40, 48, 56, 64, 80, 96, 128):
        numerator = np.sum(centered[:, :-lag] * centered[:, lag:], axis=1, keepdims=True)
        autocorrelations.append(numerator / np.maximum(energy, 1e-12))
    feature_parts.append(np.hstack(autocorrelations))

    smoothed = (bvp[:, :-4] + bvp[:, 1:-3] + bvp[:, 2:-2] + bvp[:, 3:-1] + bvp[:, 4:]) / 5.0
    smoothed_mean = smoothed.mean(axis=1, keepdims=True)
    smoothed_std = smoothed.std(axis=1, keepdims=True)
    local_maxima = (smoothed[:, 1:-1] > smoothed[:, :-2]) & (smoothed[:, 1:-1] >= smoothed[:, 2:])
    local_minima = (smoothed[:, 1:-1] < smoothed[:, :-2]) & (smoothed[:, 1:-1] <= smoothed[:, 2:])
    prominent_maxima = local_maxima & (smoothed[:, 1:-1] > smoothed_mean + 0.1 * smoothed_std)
    prominent_minima = local_minima & (smoothed[:, 1:-1] < smoothed_mean - 0.1 * smoothed_std)

    maxima_values = smoothed[:, 1:-1] * prominent_maxima
    minima_values = smoothed[:, 1:-1] * prominent_minima
    maximum_counts = prominent_maxima.sum(axis=1, keepdims=True)
    minimum_counts = prominent_minima.sum(axis=1, keepdims=True)
    feature_parts.extend(
        [
            maximum_counts,
            minimum_counts,
            maximum_counts * 6.0,
            minimum_counts * 6.0,
            maxima_values.sum(axis=1, keepdims=True) / np.maximum(maximum_counts, 1),
            minima_values.sum(axis=1, keepdims=True) / np.maximum(minimum_counts, 1),
            np.sum((centered[:, 1:] >= 0) != (centered[:, :-1] >= 0), axis=1, keepdims=True),
            prominent_maxima[:, :317].sum(axis=1, keepdims=True),
            prominent_maxima[:, 317:].sum(axis=1, keepdims=True),
        ]
    )
    return feature_parts


def acceleration_features(acceleration):
    feature_parts = []
    for axis in range(3):
        feature_parts.extend(signal_summary(acceleration[:, :, axis]))

    squared_magnitude = np.sum(acceleration * acceleration, axis=2)
    feature_parts.extend(signal_summary(squared_magnitude))
    axis_standard_deviation = acceleration.std(axis=1)
    centered = acceleration - acceleration.mean(axis=1, keepdims=True)
    covariance_xy = np.mean(centered[:, :, 0] * centered[:, :, 1], axis=1, keepdims=True)
    covariance_xz = np.mean(centered[:, :, 0] * centered[:, :, 2], axis=1, keepdims=True)
    covariance_yz = np.mean(centered[:, :, 1] * centered[:, :, 2], axis=1, keepdims=True)
    denominator_xy = np.maximum(axis_standard_deviation[:, 0:1] * axis_standard_deviation[:, 1:2], 1e-12)
    denominator_xz = np.maximum(axis_standard_deviation[:, 0:1] * axis_standard_deviation[:, 2:3], 1e-12)
    denominator_yz = np.maximum(axis_standard_deviation[:, 1:2] * axis_standard_deviation[:, 2:3], 1e-12)
    feature_parts.extend([covariance_xy / denominator_xy, covariance_xz / denominator_xz, covariance_yz / denominator_yz])
    return feature_parts


def create_features(raw_features):
    blocks = raw_features.reshape(-1, BLOCK_COUNT, SAMPLES_PER_BLOCK)
    bvp = blocks[:, :, 96:160].reshape(len(blocks), -1)
    acceleration = blocks[:, :, :96].reshape(len(blocks), BLOCK_COUNT, 3, 32)
    acceleration = acceleration.transpose(0, 1, 3, 2).reshape(len(blocks), -1, 3)
    eda = blocks[:, :, 160:].reshape(len(blocks), -1)

    feature_parts = bvp_features(bvp)
    feature_parts.extend(acceleration_features(acceleration))
    feature_parts.extend(signal_summary(eda))
    features = np.hstack(feature_parts)
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)


def select_model(features, targets, seed=0):
    """Pick the final linear model by cross-validated NMSE -- the metric the
    task is scored on -- across the permitted regularized linear families
    (ridge, lasso, elastic net). Each candidate is itself internally
    cross-validated, so this compares families on equal footing.

    The comparison runs on a random subsample when the training set is large:
    the lasso/elastic-net coordinate-descent solvers cost far more than
    ridge's closed form, and the selection only needs to rank families, not
    to produce the final fit (which is always refit on all of the data).
    """
    n_samples = features.shape[0]
    rng = np.random.default_rng(seed)
    if n_samples > 20000:
        index = rng.choice(n_samples, 20000, replace=False)
        subset_features, subset_targets = features[index], targets[index]
    else:
        subset_features, subset_targets = features, targets

    # Lasso/elastic-net alphas are kept at 0.01 and above: below that,
    # coordinate descent needs many more iterations to converge at this
    # sample size for no practical accuracy gain, which would put the
    # end-to-end runtime budget at risk. Ridge is closed-form and unrestricted.
    candidates = [
        RidgeCV(alphas=(0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)),
        LassoCV(alphas=(0.01, 0.1, 1.0, 10.0), cv=3, max_iter=3000, tol=1e-3, random_state=seed),
        ElasticNetCV(l1_ratio=(0.5, 0.9), alphas=(0.01, 0.1, 1.0, 10.0), cv=3,
                     max_iter=3000, tol=1e-3, random_state=seed),
    ]

    folds = KFold(n_splits=3, shuffle=True, random_state=seed)
    best_model, best_error = None, np.inf
    for candidate in candidates:
        errors = []
        for train_index, validation_index in folds.split(subset_features):
            candidate.fit(subset_features[train_index], subset_targets[train_index])
            residual = subset_targets[validation_index] - candidate.predict(subset_features[validation_index])
            centered = subset_targets[validation_index] - subset_targets[validation_index].mean()
            errors.append(float(residual @ residual) / float(centered @ centered))
        mean_error = float(np.mean(errors))
        if mean_error < best_error:
            best_model, best_error = candidate, mean_error
    return best_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("train_csv")
    parser.add_argument("test_csv")
    parser.add_argument("predictions_path")
    args = parser.parse_args()

    feature_columns, train_raw_features, targets = read_training_data(args.train_csv)
    test_raw_features = read_test_data(args.test_csv, feature_columns)
    train_features = create_features(train_raw_features)
    test_features = create_features(test_raw_features)

    scaler = StandardScaler()
    train_features = scaler.fit_transform(train_features)
    test_features = scaler.transform(test_features)
    model = select_model(train_features, targets)
    model.fit(train_features, targets)
    predictions = model.predict(test_features)
    np.savetxt(args.predictions_path, predictions, fmt="%.18e")


if __name__ == "__main__":
    main()
