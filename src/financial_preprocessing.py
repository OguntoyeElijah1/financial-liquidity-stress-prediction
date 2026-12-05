
"""Reusable preprocessing utilities for financial stress prediction."""

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
    RobustScaler,
    OneHotEncoder
)
from sklearn.utils.validation import check_is_fitted


ID_COLUMN = 'ID'
TARGET_COLUMN = 'liquidity_stress_next_30d'
NUMERICAL_FEATURES = ['arpu', 'age', 'x_90_d_activity_rate', 'm1_paybill_volume', 'm1_paybill_total_value', 'm1_paybill_highest_amount', 'm1_paybill_companies', 'm2_paybill_volume', 'm2_paybill_total_value', 'm2_paybill_highest_amount', 'm2_paybill_companies', 'm3_paybill_volume', 'm3_paybill_total_value', 'm3_paybill_highest_amount', 'm3_paybill_companies', 'm4_paybill_volume', 'm4_paybill_total_value', 'm4_paybill_highest_amount', 'm4_paybill_companies', 'm5_paybill_volume', 'm5_paybill_total_value', 'm5_paybill_highest_amount', 'm5_paybill_companies', 'm6_paybill_volume', 'm6_paybill_total_value', 'm6_paybill_highest_amount', 'm6_paybill_companies', 'm1_merchantpay_volume', 'm1_merchantpay_total_value', 'm1_merchantpay_highest_amount', 'm1_merchantpay_merchants', 'm2_merchantpay_volume', 'm2_merchantpay_total_value', 'm2_merchantpay_highest_amount', 'm2_merchantpay_merchants', 'm3_merchantpay_volume', 'm3_merchantpay_total_value', 'm3_merchantpay_highest_amount', 'm3_merchantpay_merchants', 'm4_merchantpay_volume', 'm4_merchantpay_total_value', 'm4_merchantpay_highest_amount', 'm4_merchantpay_merchants', 'm5_merchantpay_volume', 'm5_merchantpay_total_value', 'm5_merchantpay_highest_amount', 'm5_merchantpay_merchants', 'm6_merchantpay_volume', 'm6_merchantpay_total_value', 'm6_merchantpay_highest_amount', 'm6_merchantpay_merchants', 'm1_transfer_from_bank_volume', 'm1_transfer_from_bank_total_value', 'm1_transfer_from_bank_highest_amount', 'm1_transfer_from_bank_banks', 'm2_transfer_from_bank_volume', 'm2_transfer_from_bank_total_value', 'm2_transfer_from_bank_highest_amount', 'm2_transfer_from_bank_banks', 'm3_transfer_from_bank_volume', 'm3_transfer_from_bank_total_value', 'm3_transfer_from_bank_highest_amount', 'm3_transfer_from_bank_banks', 'm4_transfer_from_bank_volume', 'm4_transfer_from_bank_total_value', 'm4_transfer_from_bank_highest_amount', 'm4_transfer_from_bank_banks', 'm5_transfer_from_bank_volume', 'm5_transfer_from_bank_total_value', 'm5_transfer_from_bank_highest_amount', 'm5_transfer_from_bank_banks', 'm6_transfer_from_bank_volume', 'm6_transfer_from_bank_total_value', 'm6_transfer_from_bank_highest_amount', 'm6_transfer_from_bank_banks', 'm1_mm_send_volume', 'm1_mm_send_total_value', 'm1_mm_send_highest_amount', 'm1_mm_send_recipients', 'm2_mm_send_volume', 'm2_mm_send_total_value', 'm2_mm_send_highest_amount', 'm2_mm_send_recipients', 'm3_mm_send_volume', 'm3_mm_send_total_value', 'm3_mm_send_highest_amount', 'm3_mm_send_recipients', 'm4_mm_send_volume', 'm4_mm_send_total_value', 'm4_mm_send_highest_amount', 'm4_mm_send_recipients', 'm5_mm_send_volume', 'm5_mm_send_total_value', 'm5_mm_send_highest_amount', 'm5_mm_send_recipients', 'm6_mm_send_volume', 'm6_mm_send_total_value', 'm6_mm_send_highest_amount', 'm6_mm_send_recipients', 'm1_received_volume', 'm1_received_total_value', 'm1_received_highest_amount', 'm1_received_senders', 'm2_received_volume', 'm2_received_total_value', 'm2_received_highest_amount', 'm2_received_senders', 'm3_received_volume', 'm3_received_total_value', 'm3_received_highest_amount', 'm3_received_senders', 'm4_received_volume', 'm4_received_total_value', 'm4_received_highest_amount', 'm4_received_senders', 'm5_received_volume', 'm5_received_total_value', 'm5_received_highest_amount', 'm5_received_senders', 'm6_received_volume', 'm6_received_total_value', 'm6_received_highest_amount', 'm6_received_senders', 'm1_deposit_volume', 'm1_deposit_total_value', 'm1_deposit_highest_amount', 'm1_deposit_agents', 'm2_deposit_volume', 'm2_deposit_total_value', 'm2_deposit_highest_amount', 'm2_deposit_agents', 'm3_deposit_volume', 'm3_deposit_total_value', 'm3_deposit_highest_amount', 'm3_deposit_agents', 'm4_deposit_volume', 'm4_deposit_total_value', 'm4_deposit_highest_amount', 'm4_deposit_agents', 'm5_deposit_volume', 'm5_deposit_total_value', 'm5_deposit_highest_amount', 'm5_deposit_agents', 'm6_deposit_volume', 'm6_deposit_total_value', 'm6_deposit_highest_amount', 'm6_deposit_agents', 'm1_withdraw_volume', 'm1_withdraw_total_value', 'm1_withdraw_highest_amount', 'm1_withdraw_agents', 'm2_withdraw_volume', 'm2_withdraw_total_value', 'm2_withdraw_highest_amount', 'm2_withdraw_agents', 'm3_withdraw_volume', 'm3_withdraw_total_value', 'm3_withdraw_highest_amount', 'm3_withdraw_agents', 'm4_withdraw_volume', 'm4_withdraw_total_value', 'm4_withdraw_highest_amount', 'm4_withdraw_agents', 'm5_withdraw_volume', 'm5_withdraw_total_value', 'm5_withdraw_highest_amount', 'm5_withdraw_agents', 'm6_withdraw_volume', 'm6_withdraw_total_value', 'm6_withdraw_highest_amount', 'm6_withdraw_agents', 'm1_daily_avg_bal', 'm2_daily_avg_bal', 'm3_daily_avg_bal', 'm4_daily_avg_bal', 'm5_daily_avg_bal', 'm6_daily_avg_bal']
CATEGORICAL_FEATURES = ['gender', 'region', 'smartphone', 'segment', 'earning_pattern']
PREPROCESSING_SPECS = {'T02': {'name': 'Linear standard', 'log_transform': False, 'scaler': 'standard'}, 'T03': {'name': 'Linear log-standard', 'log_transform': True, 'scaler': 'standard'}, 'T04': {'name': 'Linear robust', 'log_transform': False, 'scaler': 'robust'}, 'T05': {'name': 'Linear log-robust', 'log_transform': True, 'scaler': 'robust'}, 'T06': {'name': 'Tree-based standard', 'log_transform': False, 'scaler': None}}
original_model_configurations = {'A': ['arpu', 'age', 'gender', 'region', 'smartphone', 'segment', 'earning_pattern', 'x_90_d_activity_rate', 'm1_paybill_volume', 'm1_paybill_total_value', 'm1_paybill_highest_amount', 'm1_paybill_companies', 'm2_paybill_volume', 'm2_paybill_total_value', 'm2_paybill_highest_amount', 'm2_paybill_companies', 'm3_paybill_volume', 'm3_paybill_total_value', 'm3_paybill_highest_amount', 'm3_paybill_companies', 'm4_paybill_volume', 'm4_paybill_total_value', 'm4_paybill_highest_amount', 'm4_paybill_companies', 'm5_paybill_volume', 'm5_paybill_total_value', 'm5_paybill_highest_amount', 'm5_paybill_companies', 'm6_paybill_volume', 'm6_paybill_total_value', 'm6_paybill_highest_amount', 'm6_paybill_companies', 'm1_merchantpay_volume', 'm1_merchantpay_total_value', 'm1_merchantpay_highest_amount', 'm1_merchantpay_merchants', 'm2_merchantpay_volume', 'm2_merchantpay_total_value', 'm2_merchantpay_highest_amount', 'm2_merchantpay_merchants', 'm3_merchantpay_volume', 'm3_merchantpay_total_value', 'm3_merchantpay_highest_amount', 'm3_merchantpay_merchants', 'm4_merchantpay_volume', 'm4_merchantpay_total_value', 'm4_merchantpay_highest_amount', 'm4_merchantpay_merchants', 'm5_merchantpay_volume', 'm5_merchantpay_total_value', 'm5_merchantpay_highest_amount', 'm5_merchantpay_merchants', 'm6_merchantpay_volume', 'm6_merchantpay_total_value', 'm6_merchantpay_highest_amount', 'm6_merchantpay_merchants', 'm1_transfer_from_bank_volume', 'm1_transfer_from_bank_total_value', 'm1_transfer_from_bank_highest_amount', 'm1_transfer_from_bank_banks', 'm2_transfer_from_bank_volume', 'm2_transfer_from_bank_total_value', 'm2_transfer_from_bank_highest_amount', 'm2_transfer_from_bank_banks', 'm3_transfer_from_bank_volume', 'm3_transfer_from_bank_total_value', 'm3_transfer_from_bank_highest_amount', 'm3_transfer_from_bank_banks', 'm4_transfer_from_bank_volume', 'm4_transfer_from_bank_total_value', 'm4_transfer_from_bank_highest_amount', 'm4_transfer_from_bank_banks', 'm5_transfer_from_bank_volume', 'm5_transfer_from_bank_total_value', 'm5_transfer_from_bank_highest_amount', 'm5_transfer_from_bank_banks', 'm6_transfer_from_bank_volume', 'm6_transfer_from_bank_total_value', 'm6_transfer_from_bank_highest_amount', 'm6_transfer_from_bank_banks', 'm1_mm_send_volume', 'm1_mm_send_total_value', 'm1_mm_send_highest_amount', 'm1_mm_send_recipients', 'm2_mm_send_volume', 'm2_mm_send_total_value', 'm2_mm_send_highest_amount', 'm2_mm_send_recipients', 'm3_mm_send_volume', 'm3_mm_send_total_value', 'm3_mm_send_highest_amount', 'm3_mm_send_recipients', 'm4_mm_send_volume', 'm4_mm_send_total_value', 'm4_mm_send_highest_amount', 'm4_mm_send_recipients', 'm5_mm_send_volume', 'm5_mm_send_total_value', 'm5_mm_send_highest_amount', 'm5_mm_send_recipients', 'm6_mm_send_volume', 'm6_mm_send_total_value', 'm6_mm_send_highest_amount', 'm6_mm_send_recipients', 'm1_received_volume', 'm1_received_total_value', 'm1_received_highest_amount', 'm1_received_senders', 'm2_received_volume', 'm2_received_total_value', 'm2_received_highest_amount', 'm2_received_senders', 'm3_received_volume', 'm3_received_total_value', 'm3_received_highest_amount', 'm3_received_senders', 'm4_received_volume', 'm4_received_total_value', 'm4_received_highest_amount', 'm4_received_senders', 'm5_received_volume', 'm5_received_total_value', 'm5_received_highest_amount', 'm5_received_senders', 'm6_received_volume', 'm6_received_total_value', 'm6_received_highest_amount', 'm6_received_senders', 'm1_deposit_volume', 'm1_deposit_total_value', 'm1_deposit_highest_amount', 'm1_deposit_agents', 'm2_deposit_volume', 'm2_deposit_total_value', 'm2_deposit_highest_amount', 'm2_deposit_agents', 'm3_deposit_volume', 'm3_deposit_total_value', 'm3_deposit_highest_amount', 'm3_deposit_agents', 'm4_deposit_volume', 'm4_deposit_total_value', 'm4_deposit_highest_amount', 'm4_deposit_agents', 'm5_deposit_volume', 'm5_deposit_total_value', 'm5_deposit_highest_amount', 'm5_deposit_agents', 'm6_deposit_volume', 'm6_deposit_total_value', 'm6_deposit_highest_amount', 'm6_deposit_agents', 'm1_withdraw_volume', 'm1_withdraw_total_value', 'm1_withdraw_highest_amount', 'm1_withdraw_agents', 'm2_withdraw_volume', 'm2_withdraw_total_value', 'm2_withdraw_highest_amount', 'm2_withdraw_agents', 'm3_withdraw_volume', 'm3_withdraw_total_value', 'm3_withdraw_highest_amount', 'm3_withdraw_agents', 'm4_withdraw_volume', 'm4_withdraw_total_value', 'm4_withdraw_highest_amount', 'm4_withdraw_agents', 'm5_withdraw_volume', 'm5_withdraw_total_value', 'm5_withdraw_highest_amount', 'm5_withdraw_agents', 'm6_withdraw_volume', 'm6_withdraw_total_value', 'm6_withdraw_highest_amount', 'm6_withdraw_agents', 'm1_daily_avg_bal', 'm2_daily_avg_bal', 'm3_daily_avg_bal', 'm4_daily_avg_bal', 'm5_daily_avg_bal', 'm6_daily_avg_bal'], 'B': ['arpu', 'age', 'gender', 'region', 'smartphone', 'segment', 'earning_pattern', 'x_90_d_activity_rate', 'm1_paybill_volume', 'm2_paybill_volume', 'm3_paybill_volume', 'm4_paybill_volume', 'm5_paybill_volume', 'm6_paybill_volume', 'm1_merchantpay_volume', 'm2_merchantpay_volume', 'm3_merchantpay_volume', 'm4_merchantpay_volume', 'm5_merchantpay_volume', 'm6_merchantpay_volume', 'm1_transfer_from_bank_volume', 'm2_transfer_from_bank_volume', 'm3_transfer_from_bank_volume', 'm4_transfer_from_bank_volume', 'm5_transfer_from_bank_volume', 'm6_transfer_from_bank_volume', 'm1_mm_send_volume', 'm2_mm_send_volume', 'm3_mm_send_volume', 'm4_mm_send_volume', 'm5_mm_send_volume', 'm6_mm_send_volume', 'm1_received_volume', 'm2_received_volume', 'm3_received_volume', 'm4_received_volume', 'm5_received_volume', 'm6_received_volume', 'm1_deposit_volume', 'm2_deposit_volume', 'm3_deposit_volume', 'm4_deposit_volume', 'm5_deposit_volume', 'm6_deposit_volume', 'm1_withdraw_volume', 'm2_withdraw_volume', 'm3_withdraw_volume', 'm4_withdraw_volume', 'm5_withdraw_volume', 'm6_withdraw_volume', 'm1_daily_avg_bal', 'm2_daily_avg_bal', 'm3_daily_avg_bal', 'm4_daily_avg_bal', 'm5_daily_avg_bal', 'm6_daily_avg_bal'], 'E': ['arpu', 'age', 'gender', 'region', 'smartphone', 'segment', 'earning_pattern', 'm4_paybill_volume', 'm5_paybill_volume', 'm6_paybill_volume', 'm4_merchantpay_volume', 'm5_merchantpay_volume', 'm6_merchantpay_volume', 'm4_transfer_from_bank_volume', 'm5_transfer_from_bank_volume', 'm6_transfer_from_bank_volume', 'm4_mm_send_volume', 'm5_mm_send_volume', 'm6_mm_send_volume', 'm4_received_volume', 'm5_received_volume', 'm6_received_volume', 'm4_deposit_volume', 'm5_deposit_volume', 'm6_deposit_volume', 'm4_withdraw_volume', 'm5_withdraw_volume', 'm6_withdraw_volume', 'm4_daily_avg_bal', 'm5_daily_avg_bal', 'm6_daily_avg_bal'], 'F': ['arpu', 'age', 'gender', 'region', 'smartphone', 'segment', 'earning_pattern', 'm1_paybill_volume', 'm2_paybill_volume', 'm3_paybill_volume', 'm1_merchantpay_volume', 'm2_merchantpay_volume', 'm3_merchantpay_volume', 'm1_transfer_from_bank_volume', 'm2_transfer_from_bank_volume', 'm3_transfer_from_bank_volume', 'm1_mm_send_volume', 'm2_mm_send_volume', 'm3_mm_send_volume', 'm1_received_volume', 'm2_received_volume', 'm3_received_volume', 'm1_deposit_volume', 'm2_deposit_volume', 'm3_deposit_volume', 'm1_withdraw_volume', 'm2_withdraw_volume', 'm3_withdraw_volume', 'm1_daily_avg_bal', 'm2_daily_avg_bal', 'm3_daily_avg_bal'], 'G': ['arpu', 'age', 'gender', 'region', 'smartphone', 'segment', 'earning_pattern'], 'E_NO_ARPU': ['age', 'gender', 'region', 'smartphone', 'segment', 'earning_pattern', 'm4_paybill_volume', 'm5_paybill_volume', 'm6_paybill_volume', 'm4_merchantpay_volume', 'm5_merchantpay_volume', 'm6_merchantpay_volume', 'm4_transfer_from_bank_volume', 'm5_transfer_from_bank_volume', 'm6_transfer_from_bank_volume', 'm4_mm_send_volume', 'm5_mm_send_volume', 'm6_mm_send_volume', 'm4_received_volume', 'm5_received_volume', 'm6_received_volume', 'm4_deposit_volume', 'm5_deposit_volume', 'm6_deposit_volume', 'm4_withdraw_volume', 'm5_withdraw_volume', 'm6_withdraw_volume', 'm4_daily_avg_bal', 'm5_daily_avg_bal', 'm6_daily_avg_bal'], 'F_NO_ARPU': ['age', 'gender', 'region', 'smartphone', 'segment', 'earning_pattern', 'm1_paybill_volume', 'm2_paybill_volume', 'm3_paybill_volume', 'm1_merchantpay_volume', 'm2_merchantpay_volume', 'm3_merchantpay_volume', 'm1_transfer_from_bank_volume', 'm2_transfer_from_bank_volume', 'm3_transfer_from_bank_volume', 'm1_mm_send_volume', 'm2_mm_send_volume', 'm3_mm_send_volume', 'm1_received_volume', 'm2_received_volume', 'm3_received_volume', 'm1_deposit_volume', 'm2_deposit_volume', 'm3_deposit_volume', 'm1_withdraw_volume', 'm2_withdraw_volume', 'm3_withdraw_volume', 'm1_daily_avg_bal', 'm2_daily_avg_bal', 'm3_daily_avg_bal'], 'G_NO_ARPU': ['age', 'gender', 'region', 'smartphone', 'segment', 'earning_pattern']}

def prepare_model_inputs(
    dataframe,
    feature_columns,
    numerical_columns,
    categorical_columns
):
    """
    Validate and extract modeling inputs without fitting
    transformations or modifying source observations.
    """

    features = list(feature_columns)
    numerical = set(numerical_columns)
    categorical = set(categorical_columns)

    if not dataframe.columns.is_unique:
        raise ValueError("Duplicate input column names detected.")

    if len(features) != len(set(features)):
        raise ValueError("Duplicate requested predictors.")

    if {ID_COLUMN, TARGET_COLUMN}.intersection(features):
        raise ValueError("Identifier or target leakage detected.")

    missing_columns = set(features) - set(dataframe.columns)

    if missing_columns:
        raise ValueError(
            f"Missing predictors: {sorted(missing_columns)}"
        )

    if numerical.intersection(categorical):
        raise ValueError("Overlapping numerical and categorical roles.")

    if numerical.union(categorical) != set(features):
        raise ValueError("Incomplete predictor type specification.")

    X = dataframe.loc[:, features].copy()

    numerical_order = [
        column for column in features if column in numerical
    ]

    categorical_order = [
        column for column in features if column in categorical
    ]

    invalid_numeric_types = [
        column for column in numerical_order
        if not pd.api.types.is_numeric_dtype(X[column])
    ]

    if invalid_numeric_types:
        raise TypeError(
            f"Invalid numerical types: {invalid_numeric_types}"
        )

    invalid_categorical_types = [
        column for column in categorical_order
        if pd.api.types.is_numeric_dtype(X[column])
    ]

    if invalid_categorical_types:
        raise TypeError(
            f"Unexpected categorical types: "
            f"{invalid_categorical_types}"
        )

    if X.isna().any().any():
        raise ValueError("Unexpected missing values detected.")

    if numerical_order:
        numerical_values = X[
            numerical_order
        ].to_numpy(dtype=float)

        if not np.isfinite(numerical_values).all():
            raise ValueError("Non-finite numerical values detected.")

    return X

class SelectiveLogTransformer(BaseEstimator, TransformerMixin):
    """
    Apply log1p to nonnegative numerical features whose
    training-fold skewness exceeds a specified threshold.

    Transformation eligibility is learned during fit().
    """

    def __init__(self, skew_threshold=2.0):
        self.skew_threshold = skew_threshold

    def fit(self, X, y=None):

        values = np.asarray(X, dtype=float)

        if values.ndim != 2 or values.shape[0] == 0:
            raise ValueError("Expected a non-empty 2D matrix.")

        if not np.isfinite(values).all():
            raise ValueError("Non-finite numerical values detected.")

        if self.skew_threshold < 0:
            raise ValueError("Skewness threshold must be nonnegative.")

        self.n_features_in_ = values.shape[1]

        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(
                X.columns,
                dtype=object
            )

        skewness = (
            pd.DataFrame(values)
            .skew()
            .fillna(0)
            .to_numpy()
        )

        nonnegative = (values >= 0).all(axis=0)

        self.skewness_ = skewness

        self.log_mask_ = (
            nonnegative
            & (skewness > self.skew_threshold)
        )

        return self

    def transform(self, X):

        check_is_fitted(self, "log_mask_")

        values = np.asarray(X, dtype=float).copy()

        if values.ndim != 2:
            raise ValueError("Expected a 2D numerical matrix.")

        if values.shape[1] != self.n_features_in_:
            raise ValueError("Unexpected numerical feature count.")

        if (
            isinstance(X, pd.DataFrame)
            and hasattr(self, "feature_names_in_")
            and not np.array_equal(
                X.columns.to_numpy(),
                self.feature_names_in_
            )
        ):
            raise ValueError("Numerical feature ordering changed.")

        if not np.isfinite(values).all():
            raise ValueError("Non-finite numerical values detected.")

        if np.any(values[:, self.log_mask_] < 0):
            raise ValueError(
                "Negative values encountered in a "
                "log-transformed feature."
            )

        values[:, self.log_mask_] = np.log1p(
            values[:, self.log_mask_]
        )

        return values

    def get_feature_names_out(self, input_features=None):

        check_is_fitted(self, "log_mask_")

        if input_features is None:

            input_features = getattr(
                self,
                "feature_names_in_",
                [
                    f"x{i}"
                    for i in range(self.n_features_in_)
                ]
            )

        input_features = np.asarray(
            input_features,
            dtype=object
        )

        if len(input_features) != self.n_features_in_:
            raise ValueError("Unexpected feature-name count.")

        return input_features

def build_preprocessor(
    feature_columns,
    numerical_columns,
    categorical_columns,
    strategy="T02",
    skew_threshold=2.0
):
    """
    Construct an unfitted preprocessing transformer.

    Compatible with original and subsequently engineered
    feature configurations.
    """

    if strategy not in PREPROCESSING_SPECS:
        raise ValueError(
            f"Unknown preprocessing strategy: {strategy}"
        )

    features = list(feature_columns)
    numerical_set = set(numerical_columns)
    categorical_set = set(categorical_columns)

    if len(features) != len(set(features)):
        raise ValueError("Duplicate predictors detected.")

    if numerical_set & categorical_set:
        raise ValueError("Overlapping predictor roles.")

    if numerical_set | categorical_set != set(features):
        raise ValueError("Incomplete predictor specification.")

    if {ID_COLUMN, TARGET_COLUMN} & set(features):
        raise ValueError("Identifier or target included.")

    numerical = [
        feature for feature in features
        if feature in numerical_set
    ]

    categorical = [
        feature for feature in features
        if feature in categorical_set
    ]

    specification = PREPROCESSING_SPECS[strategy]

    numerical_steps = []

    if specification["log_transform"]:

        numerical_steps.append((
            "selective_log",
            SelectiveLogTransformer(
                skew_threshold=skew_threshold
            )
        ))

    if specification["scaler"] == "standard":

        numerical_steps.append((
            "scaler",
            StandardScaler()
        ))

    elif specification["scaler"] == "robust":

        numerical_steps.append((
            "scaler",
            RobustScaler()
        ))

    numerical_pipeline = (
        Pipeline(numerical_steps)
        if numerical_steps
        else "passthrough"
    )

    transformers = []

    if numerical:

        transformers.append((
            "numerical",
            numerical_pipeline,
            numerical
        ))

    if categorical:

        transformers.append((
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
                dtype=np.float64
            ),
            categorical
        ))

    if not transformers:
        raise ValueError("No predictors available.")

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True
    )

def build_configuration_preprocessor(
    configuration,
    strategy="T02",
    skew_threshold=2.0
):
    """
    Construct an unfitted preprocessor for an existing
    original-feature modeling configuration.
    """

    features = original_model_configurations[configuration]

    numerical = [
        feature for feature in features
        if feature in NUMERICAL_FEATURES
    ]

    categorical = [
        feature for feature in features
        if feature in CATEGORICAL_FEATURES
    ]

    return build_preprocessor(
        feature_columns=features,
        numerical_columns=numerical,
        categorical_columns=categorical,
        strategy=strategy,
        skew_threshold=skew_threshold
    )
