
"""Deterministic financial and behavioural feature engineering."""

import numpy as np
import pandas as pd


MONTH_ORDER = ("m6", "m5", "m4", "m3", "m2", "m1")

TRANSACTION_CHANNELS = {
    "paybill": "companies",
    "merchantpay": "merchants",
    "mm_send": "recipients",
    "received": "senders",
    "transfer_from_bank": "banks",
    "deposit": "agents",
    "withdraw": "agents"
}

ID_COLUMN = "ID"
TARGET_COLUMN = "liquidity_stress_next_30d"

MONTH_POSITIONS = np.arange(6, dtype=float)

CENTERED_POSITIONS = (
    MONTH_POSITIONS - MONTH_POSITIONS.mean()
)

SLOPE_DENOMINATOR = np.sum(CENTERED_POSITIONS ** 2)


# ---------------------------------------------------------
# Common input validation
# ---------------------------------------------------------

def extract_monthly_matrix(dataframe, columns, strictly_positive=False):
    """Extract and validate six ordered numerical measurements."""

    if not dataframe.columns.is_unique:
        raise ValueError("Duplicate source column names.")

    if not dataframe.index.is_unique:
        raise ValueError("Duplicate observation indices.")

    if len(dataframe) == 0:
        raise ValueError("Empty input dataset.")

    missing = set(columns) - set(dataframe.columns)

    if missing:
        raise ValueError(f"Missing source predictors: {sorted(missing)}")

    if len(columns) != 6 or len(set(columns)) != 6:
        raise ValueError("Expected six distinct monthly measurements.")

    if not all(
        pd.api.types.is_numeric_dtype(dataframe[column])
        for column in columns
    ):
        raise TypeError("Monthly measurements must be numerical.")

    matrix = dataframe.loc[:, columns].astype(float)

    values = matrix.to_numpy()

    if not np.isfinite(values).all():
        raise ValueError("Non-finite monthly measurements detected.")

    if strictly_positive:

        if np.any(values <= 0):
            raise ValueError(
                "Balance formulas require strictly positive measurements."
            )

    elif np.any(values < 0):

        raise ValueError(
            "Negative transaction measurements detected."
        )

    return matrix


def verify_engineered_output(result, source, expected_count):
    """Validate engineered feature dimensions and row alignment."""

    if result.shape != (len(source), expected_count):
        raise ValueError("Unexpected engineered feature dimensions.")

    if not result.index.equals(source.index):
        raise ValueError("Engineered observation alignment changed.")

    if not result.columns.is_unique:
        raise ValueError("Duplicate engineered feature names.")

    if not np.isfinite(result.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite engineered values detected.")

    if {ID_COLUMN, TARGET_COLUMN} & set(result.columns):
        raise ValueError("Identifier or target in engineered outputs.")

    return result


# ---------------------------------------------------------
# Shared temporal calculations
# ---------------------------------------------------------

def calculate_window_contrasts(historical, recent):
    """Preserve the original Phase 3 temporal contrast formulas."""

    difference = recent - historical
    denominator = historical + recent

    symmetric = np.divide(
        difference.to_numpy(dtype=float),
        denominator.to_numpy(dtype=float),
        out=np.zeros(len(historical), dtype=float),
        where=denominator.to_numpy() > 0
    )

    log_contrast = (
        np.log1p(recent) - np.log1p(historical)
    )

    return difference, symmetric, log_contrast


def calculate_monthly_slope(matrix):
    """OLS slope across six equally spaced observation months."""

    return (
        matrix.to_numpy(dtype=float)
        @ CENTERED_POSITIONS
        / SLOPE_DENOMINATOR
    )


# ---------------------------------------------------------
# A. Account balance dynamics: 15 features
# ---------------------------------------------------------

def engineer_balance_features(dataframe):

    columns = [
        f"{month}_daily_avg_bal"
        for month in MONTH_ORDER
    ]

    balance = extract_monthly_matrix(
        dataframe,
        columns,
        strictly_positive=True
    )

    historical = balance.iloc[:, :3].mean(axis=1)
    recent = balance.iloc[:, 3:].mean(axis=1)
    six_month_mean = balance.mean(axis=1)

    difference = recent - historical

    standard_deviation = balance.std(axis=1, ddof=0)

    running_peak = balance.cummax(axis=1)

    drawdowns = (
        (running_peak - balance) / running_peak
    )

    features = {

        "historical_mean_balance":
            historical,

        "recent_mean_balance":
            recent,

        "six_month_mean_balance":
            six_month_mean,

        "minimum_balance":
            balance.min(axis=1),

        "maximum_balance":
            balance.max(axis=1),

        "window_balance_difference":
            difference,

        "window_balance_percentage_change":
            difference / historical * 100,

        "window_balance_log_ratio":
            np.log(recent) - np.log(historical),

        "six_month_balance_slope":
            calculate_monthly_slope(balance),

        "m1_minus_m6_balance":
            balance.iloc[:, -1] - balance.iloc[:, 0],

        "m3_minus_m4_balance":
            balance.iloc[:, 3] - balance.iloc[:, 2],

        "balance_standard_deviation":
            standard_deviation,

        "balance_coefficient_of_variation":
            standard_deviation / six_month_mean,

        "declining_month_count":
            balance.diff(axis=1).iloc[:, 1:].lt(0).sum(axis=1),

        "maximum_observed_drawdown":
            drawdowns.max(axis=1)
    }

    result = pd.DataFrame(
        features,
        index=dataframe.index
    )

    return verify_engineered_output(result, dataframe, 15)


# ---------------------------------------------------------
# B. Transaction behaviour dynamics: 110 features
# ---------------------------------------------------------

def engineer_transaction_features(dataframe):

    feature_store = {}

    historical_activity_store = {}
    recent_activity_store = {}

    for channel in TRANSACTION_CHANNELS:

        columns = [
            f"{month}_{channel}_volume"
            for month in MONTH_ORDER
        ]

        volume = extract_monthly_matrix(
            dataframe,
            columns
        )

        active = volume.gt(0)

        historical_active = active.iloc[:, :3].sum(axis=1)
        recent_active = active.iloc[:, 3:].sum(axis=1)
        total_active = active.sum(axis=1)

        historical_activity_store[channel] = historical_active
        recent_activity_store[channel] = recent_active

        historical_volume = volume.iloc[:, :3].sum(axis=1)
        recent_volume = volume.iloc[:, 3:].sum(axis=1)
        total_volume = volume.sum(axis=1)

        difference, symmetric, log_contrast = (
            calculate_window_contrasts(
                historical_volume,
                recent_volume
            )
        )

        active_array = active.to_numpy()

        inactivity_streak = np.cumprod(
            ~active_array[:, ::-1],
            axis=1
        ).sum(axis=1)

        months_since_last_activity = np.where(
            active_array.any(axis=1),
            np.argmax(active_array[:, ::-1], axis=1),
            6
        )

        cessation_count = (
            active_array[:, :-1]
            & ~active_array[:, 1:]
        ).sum(axis=1)

        resumption_count = (
            ~active_array[:, :-1]
            & active_array[:, 1:]
        ).sum(axis=1)

        channel_features = {

            "historical_active_months":
                historical_active,

            "recent_active_months":
                recent_active,

            "six_month_active_months":
                total_active,

            "active_month_change":
                recent_active - historical_active,

            "recent_inactivity_streak":
                inactivity_streak,

            "months_since_last_activity":
                months_since_last_activity,

            "historical_volume":
                historical_volume,

            "recent_volume":
                recent_volume,

            "six_month_volume":
                total_volume,

            "volume_difference":
                difference,

            "symmetric_volume_change":
                symmetric,

            "log_volume_contrast":
                log_contrast,

            "volume_slope":
                calculate_monthly_slope(volume),

            "activity_cessation_count":
                cessation_count,

            "activity_resumption_count":
                resumption_count
        }

        for name, values in channel_features.items():

            feature_store[f"{channel}_{name}"] = values

    historical_activity = pd.DataFrame(
        historical_activity_store,
        index=dataframe.index
    )

    recent_activity = pd.DataFrame(
        recent_activity_store,
        index=dataframe.index
    )

    aggregate_historical = historical_activity.sum(axis=1)
    aggregate_recent = recent_activity.sum(axis=1)

    feature_store.update({

        "aggregate_historical_active_opportunities":
            aggregate_historical,

        "aggregate_recent_active_opportunities":
            aggregate_recent,

        "aggregate_six_month_active_opportunities":
            aggregate_historical + aggregate_recent,

        "aggregate_active_opportunity_change":
            aggregate_recent - aggregate_historical,

        "aggregate_channels_with_activity_decline":
            (recent_activity < historical_activity).sum(axis=1)
    })

    result = pd.DataFrame(
        feature_store,
        index=dataframe.index
    )

    return verify_engineered_output(result, dataframe, 110)


# ---------------------------------------------------------
# C. Financial measurement sensitivity: 63 features
# ---------------------------------------------------------

def engineer_financial_sensitivity_features(dataframe):

    feature_store = {}

    for channel, counterpart in TRANSACTION_CHANNELS.items():

        measurement_suffixes = {

            "total_value": "total_value",

            "highest_amount": "highest_amount",

            "counterparts": counterpart
        }

        for measurement, suffix in measurement_suffixes.items():

            columns = [
                f"{month}_{channel}_{suffix}"
                for month in MONTH_ORDER
            ]

            matrix = extract_monthly_matrix(
                dataframe,
                columns
            )

            historical = matrix.iloc[:, :3].sum(axis=1)
            recent = matrix.iloc[:, 3:].sum(axis=1)

            difference, symmetric, log_contrast = (
                calculate_window_contrasts(
                    historical,
                    recent
                )
            )

            prefix = f"{channel}_{measurement}"

            feature_store[f"{prefix}_difference"] = difference

            feature_store[f"{prefix}_symmetric_change"] = symmetric

            feature_store[f"{prefix}_log_contrast"] = log_contrast

    result = pd.DataFrame(
        feature_store,
        index=dataframe.index
    )

    return verify_engineered_output(result, dataframe, 63)


# ---------------------------------------------------------
# D. Unified engineered feature construction
# ---------------------------------------------------------

def engineer_all_features(dataframe):
    """Generate all 188 previously assessed feature candidates."""

    result = pd.concat([

        engineer_balance_features(dataframe),

        engineer_transaction_features(dataframe),

        engineer_financial_sensitivity_features(dataframe)

    ], axis=1)

    return verify_engineered_output(result, dataframe, 188)

