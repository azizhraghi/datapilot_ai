"""Leakage-aware model evaluation using NumPy and Pandas."""
import re

import numpy as np
import pandas as pd


def prepare_features(train, evaluation, labels):
    train_arrays, evaluation_arrays, selected, excluded = [], [], [], {}
    categorical_count = len(train.select_dtypes(exclude='number').columns)
    levels_per_column = min(30, max(2, 300 // max(1, categorical_count)))
    label_series = pd.Series(labels, index=train.index)
    for column in train.columns:
        values = train[column]
        unique = values.nunique()
        identifier_name = bool(re.search(r'(^id$|(^|_)id($|_)|identifier$)', str(column).lower()))
        if unique <= 1:
            excluded[column] = 'Constant or entirely missing'
        elif identifier_name and unique >= .9 * len(values):
            excluded[column] = 'Likely unique identifier'
        elif values.astype(str).equals(label_series.astype(str)):
            excluded[column] = 'Exact copy of target in training data'
        elif not pd.api.types.is_numeric_dtype(values) and unique > 30 and unique >= .95 * len(values):
            excluded[column] = 'High-cardinality categorical identifier'
        elif pd.api.types.is_numeric_dtype(values):
            median = values.median()
            a = values.fillna(median).to_numpy(dtype=float)
            b = evaluation[column].fillna(median).to_numpy(dtype=float)
            scale = a.std() or 1
            train_arrays.append(((a - a.mean()) / scale)[:, None])
            evaluation_arrays.append(((b - a.mean()) / scale)[:, None])
            selected.append(column)
        else:
            a = values.astype('string').fillna('(missing)')
            b = evaluation[column].astype('string').fillna('(missing)')
            levels = a.value_counts().head(levels_per_column).index
            train_arrays.append(np.column_stack([(a == level).to_numpy(dtype=float) for level in levels]))
            evaluation_arrays.append(np.column_stack([(b == level).to_numpy(dtype=float) for level in levels]))
            selected.append(column)
    if not train_arrays:
        raise ValueError('No usable predictors remain after feature selection.')
    return np.hstack(train_arrays), np.hstack(evaluation_arrays), selected, excluded


def predictions(train, evaluation, labels, classification):
    neighbor_values = []
    k = min(5, len(train))
    train_norm = np.sum(train ** 2, axis=1)
    for start in range(0, len(evaluation), 128):
        batch = evaluation[start:start + 128]
        distances = np.sum(batch ** 2, axis=1)[:, None] + train_norm - 2 * batch @ train.T
        nearest = np.argpartition(distances, k - 1, axis=1)[:, :k]
        neighbor_values.extend(labels[nearest])
    if classification:
        classes = np.unique(labels)
        centroids = np.array([train[labels == label].mean(axis=0) for label in classes])
        nearest_centroid = classes[np.argmin(np.sum((evaluation[:, None, :] - centroids[None, :, :]) ** 2, axis=2), axis=1)]
        knn = np.array([pd.Series(values).mode().iloc[0] for values in neighbor_values])
        return {'Majority baseline': np.repeat(pd.Series(labels).mode().iloc[0], len(evaluation)), 'Nearest Centroid': nearest_centroid, 'K-Nearest Neighbors': knn}
    design = np.column_stack([np.ones(len(train)), train])
    penalty = np.eye(design.shape[1])
    penalty[0, 0] = 0
    weights = np.linalg.solve(design.T @ design + penalty, design.T @ labels.astype(float))
    ridge = np.column_stack([np.ones(len(evaluation)), evaluation]) @ weights
    return {'Mean baseline': np.repeat(np.mean(labels), len(evaluation)), 'Ridge Regression': ridge, 'K-Nearest Neighbors': np.mean(neighbor_values, axis=1)}


def score(actual, predicted, classification):
    if classification:
        weighted_f1 = 0.0
        for label in np.unique(actual):
            truth, guess = actual == label, predicted == label
            weighted_f1 += truth.sum() / len(actual) * (2 * (truth & guess).sum() / (truth.sum() + guess.sum()))
        return {'accuracy': float(np.mean(actual == predicted)), 'f1': float(weighted_f1)}
    errors = actual.astype(float) - predicted
    variance = np.sum((actual - np.mean(actual)) ** 2)
    return {'r2': float(1 - np.sum(errors ** 2) / variance) if variance else 0.0, 'mae': float(np.mean(np.abs(errors)))}


def stratified_parts(labels, parts, rng, classification):
    groups = [np.flatnonzero(labels == label) for label in np.unique(labels)] if classification else [np.arange(len(labels))]
    folds = [[] for _ in range(parts)]
    for group in groups:
        for index, split in enumerate(np.array_split(rng.permutation(group), parts)):
            folds[index].extend(split.tolist())
    return [np.asarray(fold, dtype=int) for fold in folds]


def evaluate_models(data, target, task):
    data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=[target])
    if len(data) < 20 or len(data.columns) < 2 or data[target].nunique() < 2:
        raise ValueError('Need at least 20 complete target rows, at least one predictor and a variable target.')
    available_rows = len(data)
    if len(data) > 5000:
        data = data.sample(5000, random_state=42)
    features = data.drop(columns=[target]).reset_index(drop=True)
    labels = data[target].reset_index(drop=True)
    classification = task == 'Classification' or (task == 'Auto' and (not pd.api.types.is_numeric_dtype(labels) or labels.nunique() <= 10))
    if not classification and not pd.api.types.is_numeric_dtype(labels):
        raise ValueError('Regression requires a numeric target.')
    if classification:
        labels = labels.astype(str)
        counts = labels.value_counts()
        if counts.min() < 4 or len(counts) > 30:
            raise ValueError('Classification requires at least four records per class and at most 30 classes for stratified evaluation.')
    labels = labels.to_numpy()
    rng = np.random.default_rng(42)
    holdout = stratified_parts(labels, 5, rng, classification)[0]
    training = np.setdiff1d(np.arange(len(labels)), holdout)
    training_labels = labels[training]
    folds = min(5, int(pd.Series(training_labels).value_counts().min())) if classification else 5
    if folds < 2:
        raise ValueError('There are too few training examples for cross-validation.')
    partitions = stratified_parts(training_labels, folds, rng, classification)
    validation_scores = {}
    for validation_fold in partitions:
        fit_ids = training[np.setdiff1d(np.arange(len(training)), validation_fold)]
        validation_ids = training[validation_fold]
        train, validation, _, _ = prepare_features(features.iloc[fit_ids], features.iloc[validation_ids], labels[fit_ids])
        for name, predicted in predictions(train, validation, labels[fit_ids], classification).items():
            validation_scores.setdefault(name, []).append(score(labels[validation_ids], predicted, classification))
    metric = 'f1' if classification else 'r2'
    models = []
    for name, values in validation_scores.items():
        means = {key: round(float(np.mean([result[key] for result in values])), 4) for key in values[0]}
        models.append({'model': name, **means, 'cv_std': round(float(np.std([result[metric] for result in values])), 4), 'baseline': 'baseline' in name})
    models.sort(key=lambda result: result[metric], reverse=True)
    best = models[0]['model']
    train, test, selected, excluded = prepare_features(features.iloc[training], features.iloc[holdout], labels[training])
    candidates = predictions(train, test, labels[training], classification)
    predicted = candidates[best]
    actual = labels[holdout]
    baseline = 'Majority baseline' if classification else 'Mean baseline'
    test_metrics = {key: round(value, 4) for key, value in score(actual, predicted, classification).items()}
    baseline_metrics = {key: round(value, 4) for key, value in score(actual, candidates[baseline], classification).items()}
    if classification:
        categories = np.unique(labels).tolist()
        matrix = [[int(((actual == left) & (predicted == right)).sum()) for right in categories] for left in categories]
        diagnostics = {'kind': 'confusion', 'labels': categories, 'matrix': matrix}
    else:
        diagnostics = {'kind': 'residual', 'data': [{'x': round(float(estimate), 4), 'y': round(float(truth - estimate), 4)} for estimate, truth in zip(predicted[:350], actual[:350])]}
    return {'status': 'Completed', 'task': 'Classification' if classification else 'Regression', 'target': target,
            'available_rows': available_rows, 'train_rows': len(training), 'test_rows': len(holdout), 'cv_folds': folds,
            'selection_metric': metric, 'best': best, 'models': models, 'test_metrics': test_metrics,
            'baseline_metrics': baseline_metrics, 'selected_features': selected, 'excluded_features': excluded, 'diagnostics': diagnostics}
