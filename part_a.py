#!/usr/bin/env python3
import argparse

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


def fit_closed_form(features, targets):
    design_matrix = np.column_stack((np.ones(features.shape[0]), features))
    parameters = np.linalg.inv(design_matrix.T @ design_matrix) @ design_matrix.T @ targets
    return parameters


def write_vector(path, values):
    np.savetxt(path, values, fmt="%.18e")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("train_csv")
    parser.add_argument("test_csv")
    parser.add_argument("predictions_path")
    parser.add_argument("weights_path")
    args = parser.parse_args()

    feature_columns, train_features, targets = read_training_data(args.train_csv)
    test_features = read_test_data(args.test_csv, feature_columns)
    parameters = fit_closed_form(train_features, targets)

    predictions = parameters[0] + test_features @ parameters[1:]
    write_vector(args.predictions_path, predictions)
    write_vector(args.weights_path, parameters)


if __name__ == "__main__":
    main()
