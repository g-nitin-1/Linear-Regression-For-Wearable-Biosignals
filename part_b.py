#!/usr/bin/env python3
import argparse
import re

import numpy as np
import pandas as pd


TARGET_COLUMN = "hr"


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


def read_fold_ends(path, example_count):
    content = open(path, encoding="utf-8").read()
    match = re.search(r"\[(.*?)\]", content, flags=re.DOTALL)
    if match is None:
        raise ValueError("folds file must contain a bracketed list of fold ending indices")

    fold_ends = [int(value.strip()) for value in match.group(1).split(",") if value.strip()]
    if len(fold_ends) != 5 or fold_ends[-1] != example_count:
        raise ValueError("folds file must define five folds that cover all training examples")
    if any(end <= start for start, end in zip([0, *fold_ends[:-1]], fold_ends)):
        raise ValueError("fold ending indices must be strictly increasing")
    return fold_ends


def read_lambdas(path):
    values = [line.strip() for line in open(path, encoding="utf-8") if line.strip()]
    lambdas = np.asarray([float(value) for value in values], dtype=np.float64)
    if not len(lambdas) or np.any(lambdas < 0):
        raise ValueError("regularization values must be non-negative and non-empty")
    return lambdas


def ridge_parameters(gram_matrix, target_product, regularizer, regularization):
    return np.linalg.inv(gram_matrix + regularization * regularizer) @ target_product


def cross_validation_errors(design_matrix, targets, fold_ends, lambdas):
    feature_count = design_matrix.shape[1]
    regularizer = np.eye(feature_count)
    regularizer[0, 0] = 0.0
    full_gram = design_matrix.T @ design_matrix
    full_target_product = design_matrix.T @ targets
    errors = np.empty(len(lambdas), dtype=np.float64)

    fold_starts = [0, *fold_ends[:-1]]
    fold_statistics = []
    for start, end in zip(fold_starts, fold_ends):
        validation_features = design_matrix[start:end]
        validation_targets = targets[start:end]
        fold_statistics.append(
            (
                validation_features,
                validation_targets,
                validation_features.T @ validation_features,
                validation_features.T @ validation_targets,
            )
        )

    for lambda_index, regularization in enumerate(lambdas):
        fold_errors = []
        for validation_features, validation_targets, validation_gram, validation_target_product in fold_statistics:
            training_gram = full_gram - validation_gram
            training_target_product = full_target_product - validation_target_product
            parameters = ridge_parameters(
                training_gram, training_target_product, regularizer, regularization
            )
            residuals = validation_targets - validation_features @ parameters
            centered_targets = validation_targets - validation_targets.mean()
            fold_errors.append((residuals @ residuals) / (centered_targets @ centered_targets))
        errors[lambda_index] = np.mean(fold_errors)
    return errors, regularizer, full_gram, full_target_product


def write_vector(path, values):
    np.savetxt(path, values, fmt="%.18e")


def write_cv_errors(path, lambdas, errors):
    with open(path, "w", encoding="utf-8") as handle:
        for regularization, error in zip(lambdas, errors):
            handle.write(f"{regularization:.18e},{error:.18e}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("train_csv")
    parser.add_argument("test_csv")
    parser.add_argument("folds_path")
    parser.add_argument("regularization_path")
    parser.add_argument("predictions_path")
    parser.add_argument("weights_path")
    parser.add_argument("best_lambda_path")
    parser.add_argument("crossvalidation_errors_path")
    args = parser.parse_args()

    feature_columns, train_features, targets = read_training_data(args.train_csv)
    test_features = read_test_data(args.test_csv, feature_columns)
    fold_ends = read_fold_ends(args.folds_path, len(targets))
    lambdas = read_lambdas(args.regularization_path)

    design_matrix = np.column_stack((np.ones(train_features.shape[0]), train_features))
    errors, regularizer, full_gram, full_target_product = cross_validation_errors(
        design_matrix, targets, fold_ends, lambdas
    )
    best_index = int(np.argmin(errors))
    best_lambda = lambdas[best_index]
    parameters = ridge_parameters(full_gram, full_target_product, regularizer, best_lambda)

    predictions = parameters[0] + test_features @ parameters[1:]
    write_vector(args.predictions_path, predictions)
    write_vector(args.weights_path, parameters)
    write_vector(args.best_lambda_path, np.asarray([best_lambda]))
    write_cv_errors(args.crossvalidation_errors_path, lambdas, errors)


if __name__ == "__main__":
    main()
