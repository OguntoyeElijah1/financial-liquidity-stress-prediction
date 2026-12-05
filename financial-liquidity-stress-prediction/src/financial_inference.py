
"""Portable inference for the frozen financial stress models."""

import numpy as np
import pandas as pd

import financial_configurations as configuration_module


def prepare_frozen_inputs(dataframe, specification):
    """Reproduce the frozen modeling feature architecture."""

    model_spec = specification["model_specification"]

    configuration = model_spec["configuration"]

    X = configuration_module.prepare_configuration(
        configuration,
        dataframe
    ).copy(deep=True)

    expected_columns = model_spec["ordered_input_features"]

    if X.columns.tolist() != expected_columns:
        raise ValueError(
            "Frozen input feature ordering does not match."
        )

    if not X.index.equals(dataframe.index):
        raise ValueError(
            "Prepared input index does not match source data."
        )

    excluded_columns = model_spec["excluded_columns"]

    neutralization_value = model_spec[
        "neutralization_value"
    ]

    for column in excluded_columns:

        if not pd.api.types.is_numeric_dtype(X[column]):
            raise TypeError(
                f"Neutralized feature is not numeric: {column}"
            )

        X[column] = np.full(
            len(X),
            neutralization_value,
            dtype=X[column].dtype
        )

    if not X[excluded_columns].eq(
        neutralization_value
    ).all().all():

        raise ValueError(
            "Frozen numerical neutralization failed."
        )

    if not X.columns.is_unique:
        raise ValueError("Duplicate feature names detected.")

    if X.isna().any().any():
        raise ValueError("Missing modeling inputs detected.")

    numerical = X.select_dtypes(include=[np.number])

    if not np.isfinite(numerical.to_numpy()).all():
        raise ValueError("Non-finite numerical inputs detected.")

    return X


def apply_frozen_calibration(probabilities, calibration_spec):
    """Apply a previously fitted probability mapping."""

    probabilities = np.asarray(
        probabilities,
        dtype=float
    )

    if (
        not np.isfinite(probabilities).all()
        or np.any(probabilities < 0)
        or np.any(probabilities > 1)
    ):
        raise ValueError("Invalid raw probabilities.")

    method = calibration_spec["method"]

    if method == "CAL01":

        calibrated = probabilities.copy()

    elif method == "CAL02":

        epsilon = calibration_spec["epsilon"]

        clipped = np.clip(
            probabilities,
            epsilon,
            1 - epsilon
        )

        logits = np.log(
            clipped / (1 - clipped)
        )

        logits = (
            calibration_spec["coefficient"] * logits
            + calibration_spec["intercept"]
        )

        calibrated = 1 / (
            1 + np.exp(-np.clip(logits, -700, 700))
        )

    elif method == "CAL03":

        calibrated = np.interp(
            probabilities,
            calibration_spec["x_thresholds"],
            calibration_spec["y_thresholds"]
        )

    else:

        raise ValueError(
            f"Unsupported calibration method: {method}"
        )

    if (
        not np.isfinite(calibrated).all()
        or np.any(calibrated < 0)
        or np.any(calibrated > 1)
    ):
        raise ValueError("Invalid calibrated probabilities.")

    return calibrated


def predict_frozen_inputs(bundle, X):
    """Predict from already prepared and neutralized inputs."""

    specification = bundle["specification"]

    expected_columns = specification[
        "model_specification"
    ]["ordered_input_features"]

    if X.columns.tolist() != expected_columns:
        raise ValueError("Prediction feature schema mismatch.")

    model_spec = specification["model_specification"]

    if not X[model_spec["excluded_columns"]].eq(
        model_spec["neutralization_value"]
    ).all().all():

        raise ValueError(
            "Required feature neutralization is missing."
        )

    pipeline = bundle["pipeline"]

    preprocessor = pipeline.named_steps["preprocessor"]

    classifier = pipeline.named_steps["classifier"]

    transformed = preprocessor.transform(X)

    transformed = np.asarray(transformed)

    if not np.isfinite(transformed).all():
        raise ValueError("Invalid transformed prediction inputs.")

    if transformed.shape[1] != bundle["transformed_feature_count"]:
        raise ValueError("Transformed feature count mismatch.")

    # Use the fitted internal feature names for LightGBM.
    #
    # Named-versus-unnamed prediction equivalence must have
    # been verified before the model bundle is released.

    if model_spec["model"] == "LGBMClassifier":

        if not bundle["named_unnamed_equivalence_verified"]:

            raise ValueError(
                "LightGBM prediction equivalence is unverified."
            )

        fitted_names = list(classifier.feature_name_)

        if len(fitted_names) != transformed.shape[1]:
            raise ValueError(
                "LightGBM fitted feature count mismatch."
            )

        classifier_inputs = pd.DataFrame(
            transformed,
            columns=fitted_names,
            index=X.index
        )

    else:

        classifier_inputs = transformed

    classes = np.asarray(classifier.classes_)

    positive_indices = np.flatnonzero(classes == 1)

    if len(positive_indices) != 1:
        raise ValueError("Positive class is not uniquely defined.")

    raw_probabilities = classifier.predict_proba(
        classifier_inputs
    )[:, positive_indices[0]]

    raw_probabilities = np.asarray(
        raw_probabilities,
        dtype=float
    )

    calibration_spec = specification[
        "probability_calibration"
    ]["calibration_specification"]

    calibrated_probabilities = apply_frozen_calibration(
        raw_probabilities,
        calibration_spec
    )

    threshold = float(
        specification["classification_policy"]["threshold"]
    )

    predictions = (
        calibrated_probabilities >= threshold
    ).astype(int)

    return pd.DataFrame({

        "raw_stress_probability": raw_probabilities,

        "stress_probability": calibrated_probabilities,

        "predicted_target": predictions

    }, index=X.index)


def predict_financial_stress(bundle, dataframe):
    """Complete raw-data-to-prediction inference workflow."""

    X = prepare_frozen_inputs(
        dataframe,
        bundle["specification"]
    )

    predictions = predict_frozen_inputs(bundle, X)

    if not predictions.index.equals(dataframe.index):
        raise ValueError("Prediction alignment failed.")

    return predictions
