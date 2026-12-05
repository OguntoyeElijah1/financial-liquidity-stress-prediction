
"""Leakage-aware cross-validation and model evaluation utilities."""

import time
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    brier_score_loss,
    confusion_matrix
)

from imblearn.pipeline import Pipeline as ImbalancedPipeline
from imblearn.over_sampling import RandomOverSampler

from financial_configurations import (
    build_modeling_preprocessor,
    configuration_registry
)


# ---------------------------------------------------------
# A. Classification evaluation
# ---------------------------------------------------------

def evaluate_probabilities(y_true, probabilities, threshold=0.50):

    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities, dtype=float)

    if y_true.ndim != 1 or probabilities.ndim != 1:
        raise ValueError("Expected one-dimensional inputs.")

    if len(y_true) != len(probabilities):
        raise ValueError("Target and prediction length mismatch.")

    if set(np.unique(y_true)) != {0, 1}:
        raise ValueError("Both binary target classes are required.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite probability estimates.")

    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Probabilities outside valid bounds.")

    if not 0 <= threshold <= 1:
        raise ValueError("Invalid classification threshold.")

    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {

        "average_precision": float(
            average_precision_score(y_true, probabilities)
        ),

        "roc_auc": float(
            roc_auc_score(y_true, probabilities)
        ),

        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, predictions)
        ),

        "precision": float(
            precision_score(
                y_true, predictions, zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_true, predictions, zero_division=0
            )
        ),

        "f1": float(
            f1_score(
                y_true, predictions, zero_division=0
            )
        ),

        "mcc": float(
            matthews_corrcoef(y_true, predictions)
        ),

        "brier_score": float(
            brier_score_loss(y_true, probabilities)
        ),

        "true_negatives": int(tn),

        "false_positives": int(fp),

        "false_negatives": int(fn),

        "true_positives": int(tp)
    }


# ---------------------------------------------------------
# B. Construct an unfitted modeling pipeline
# ---------------------------------------------------------

def build_training_pipeline(
    estimator,
    configuration,
    preprocessing_strategy="T06",
    imbalance_strategy="I01",
    random_state=42,
    sampling_strategy=0.50
):

    if imbalance_strategy not in {"I01", "I02", "I03"}:
        raise ValueError("Unsupported imbalance strategy.")

    classifier = clone(estimator)

    # The training engine manages class weighting centrally.
    # Avoid accidental double weighting.

    parameters = classifier.get_params(deep=False)

    if parameters.get("class_weight") is not None:
        raise ValueError(
            "Use the imbalance strategy instead of "
            "preconfigured class weights."
        )

    if parameters.get("scale_pos_weight") not in (None, 1, 1.0):
        raise ValueError(
            "Preconfigured scale_pos_weight is not permitted."
        )

    if parameters.get("is_unbalance", False):
        raise ValueError(
            "Preconfigured imbalance weighting is not permitted."
        )

    if "random_state" in parameters:
        classifier.set_params(random_state=random_state)

    preprocessor = build_modeling_preprocessor(
        configuration=configuration,
        strategy=preprocessing_strategy
    )

    if imbalance_strategy == "I03":

        if not 0 < sampling_strategy <= 1:
            raise ValueError("Invalid oversampling ratio.")

        return ImbalancedPipeline([

            ("preprocessor", preprocessor),

            (
                "sampler",
                RandomOverSampler(
                    sampling_strategy=sampling_strategy,
                    random_state=random_state
                )
            ),

            ("classifier", classifier)
        ])

    return Pipeline([

        ("preprocessor", preprocessor),

        ("classifier", classifier)
    ])


# ---------------------------------------------------------
# C. Fit using training observations only
# ---------------------------------------------------------

def fit_training_pipeline(
    pipeline,
    X_train,
    y_train,
    imbalance_strategy="I01"
):

    if imbalance_strategy == "I02":

        sample_weights = compute_sample_weight(
            class_weight="balanced",
            y=y_train
        )

        pipeline.fit(

            X_train,

            y_train,

            classifier__sample_weight=sample_weights
        )

    else:

        pipeline.fit(X_train, y_train)

    return pipeline


# ---------------------------------------------------------
# D. Extract positive-class probabilities
# ---------------------------------------------------------

def predict_positive_probability(pipeline, X):

    probabilities = pipeline.predict_proba(X)

    classes = np.asarray(
        pipeline.named_steps["classifier"].classes_
    )

    positive_position = np.flatnonzero(classes == 1)

    if len(positive_position) != 1:
        raise ValueError("Positive class not uniquely identified.")

    return probabilities[:, positive_position[0]]


# ---------------------------------------------------------
# E. Reusable cross-validation engine
# ---------------------------------------------------------

def run_cross_validation(
    estimator,
    X,
    y,
    cv_splits,
    configuration,
    preprocessing_strategy="T06",
    imbalance_strategy="I01",
    threshold=0.50,
    random_state=42,
    sampling_strategy=0.50,
    experiment_name=None,
    verbose=True
):

    if not X.index.equals(y.index):
        raise ValueError("Feature-target alignment mismatch.")

    if not X.index.is_unique:
        raise ValueError("Duplicate observation indices.")

    if list(X.columns) != configuration_registry[configuration]:
        raise ValueError("Unexpected configuration feature order.")

    if set(y.unique()) != {0, 1}:
        raise ValueError("Expected binary classification target.")

    # Verify fold coverage before any fitting.

    cv_splits = list(cv_splits)

    coverage = np.zeros(len(y), dtype=int)

    for train_positions, val_positions in cv_splits:

        train_positions = np.asarray(train_positions)
        val_positions = np.asarray(val_positions)

        if len(train_positions) == 0 or len(val_positions) == 0:
            raise ValueError("Empty training or validation fold.")

        if (
            train_positions.min() < 0
            or val_positions.min() < 0
            or train_positions.max() >= len(y)
            or val_positions.max() >= len(y)
        ):
            raise ValueError("Invalid fold positions.")

        if (
            len(np.unique(train_positions)) != len(train_positions)
            or len(np.unique(val_positions)) != len(val_positions)
        ):
            raise ValueError("Duplicate fold positions.")

        if np.intersect1d(train_positions, val_positions).size:
            raise ValueError("Training-validation overlap.")

        if np.union1d(train_positions, val_positions).size != len(y):
            raise ValueError("Incomplete fold membership.")

        coverage[val_positions] += 1

    if not np.all(coverage == 1):
        raise ValueError("Invalid out-of-fold validation coverage.")

    oof_probabilities = np.full(len(y), np.nan)

    oof_folds = np.full(len(y), -1, dtype=int)

    fold_records = []

    start_time = time.perf_counter()

    for fold_number, (train_positions, val_positions) in enumerate(
        cv_splits, start=1
    ):

        X_train = X.iloc[train_positions]
        y_train = y.iloc[train_positions]

        X_val = X.iloc[val_positions]
        y_val = y.iloc[val_positions]

        pipeline = build_training_pipeline(

            estimator=estimator,

            configuration=configuration,

            preprocessing_strategy=preprocessing_strategy,

            imbalance_strategy=imbalance_strategy,

            random_state=random_state,

            sampling_strategy=sampling_strategy
        )

        fit_start = time.perf_counter()

        pipeline = fit_training_pipeline(

            pipeline,

            X_train,

            y_train,

            imbalance_strategy
        )

        fit_seconds = time.perf_counter() - fit_start

        predict_start = time.perf_counter()

        probabilities = predict_positive_probability(
            pipeline, X_val
        )

        predict_seconds = time.perf_counter() - predict_start

        metrics = evaluate_probabilities(
            y_val,
            probabilities,
            threshold
        )

        oof_probabilities[val_positions] = probabilities
        oof_folds[val_positions] = fold_number

        fold_records.append({

            "fold": fold_number,

            "training_observations": len(y_train),

            "validation_observations": len(y_val),

            "training_stress_prevalence": float(y_train.mean()),

            "validation_stress_prevalence": float(y_val.mean()),

            "fit_seconds": fit_seconds,

            "predict_seconds": predict_seconds,

            **metrics
        })

        if verbose:

            print(
                f"Fold {fold_number}/{len(cv_splits)} | "
                f"AP={metrics['average_precision']:.6f} | "
                f"AUC={metrics['roc_auc']:.6f} | "
                f"Fit={fit_seconds:.2f}s"
            )

        # Retain predictions and metrics, not every fitted model.

        del pipeline

    if not np.isfinite(oof_probabilities).all():
        raise ValueError("Incomplete out-of-fold probabilities.")

    if np.any(oof_folds < 1):
        raise ValueError("Incomplete out-of-fold assignments.")

    fold_metrics = pd.DataFrame(fold_records)

    metric_names = [

        "average_precision",
        "roc_auc",
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "mcc",
        "brier_score"
    ]

    summary = {

        "experiment": (
            experiment_name
            or type(estimator).__name__
        ),

        "model": type(estimator).__name__,

        "configuration": configuration,

        "preprocessing_strategy": preprocessing_strategy,

        "imbalance_strategy": imbalance_strategy,

        "input_predictors": X.shape[1],

        "cv_folds": len(cv_splits),

        "threshold": float(threshold),

        "elapsed_seconds": time.perf_counter() - start_time
    }

    for metric in metric_names:

        summary[f"cv_mean_{metric}"] = float(
            fold_metrics[metric].mean()
        )

        summary[f"cv_std_{metric}"] = float(
            fold_metrics[metric].std(ddof=1)
        )

    oof_metrics = evaluate_probabilities(
        y,
        oof_probabilities,
        threshold
    )

    summary.update({

        f"oof_{metric}": value

        for metric, value in oof_metrics.items()
    })

    oof_predictions = pd.DataFrame({

        "validation_fold": oof_folds,

        "actual_target": y.to_numpy(),

        "stress_probability": oof_probabilities,

        "predicted_target": (
            oof_probabilities >= threshold
        ).astype(int)

    }, index=X.index)

    return {

        "summary": summary,

        "fold_metrics": fold_metrics,

        "oof_predictions": oof_predictions
    }

