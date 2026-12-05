
"""Reusable experiment execution and persistence utilities."""

import json
import hashlib
import warnings
import sklearn
import numpy as np
import pandas as pd

from datetime import datetime, timezone
from sklearn.exceptions import ConvergenceWarning

import financial_training as training_module


def dataframe_fingerprint(dataframe):
    return hashlib.sha256(pd.util.hash_pandas_object(dataframe, index=True).to_numpy().tobytes()).hexdigest()

def execute_model_experiment(experiment_id, estimator, configuration, preprocessing_strategy, imbalance_strategy='I01', report_dir=None, prediction_dir=None, checkpoint_dir=None, sampling_strategy=0.5, *, context):
    get_modeling_inputs = context['get_modeling_inputs']
    y_development = context['y_development']
    development_df = context['development_df']
    cv_splits = context['cv_splits']
    validation_fold_assignments = context['validation_fold_assignments']
    ID_COLUMN = context['ID_COLUMN']
    RANDOM_SEED = context['RANDOM_SEED']
    SOURCE_DIR = context['SOURCE_DIR']
    cv_assignment_path = context['cv_assignment_path']
    partition_assignment_path = context['partition_assignment_path']
    calculate_sha256 = context['calculate_sha256']
    if report_dir is None:
        report_dir = context['report_dir']
    if prediction_dir is None:
        prediction_dir = context['prediction_dir']
    if checkpoint_dir is None:
        checkpoint_dir = context['checkpoint_dir']
    X = get_modeling_inputs(configuration)
    assert X.index.equals(y_development.index)
    model_name = type(estimator).__name__
    experiment_name = f'{experiment_id}_{model_name}_{configuration}_{preprocessing_strategy}_{imbalance_strategy}'
    for directory in [report_dir, prediction_dir, checkpoint_dir]:
        directory.mkdir(parents=True, exist_ok=True)
    metrics_path = report_dir / f'{experiment_id}_fold_metrics.csv'
    predictions_path = prediction_dir / f'{experiment_id}_oof_predictions.csv'
    checkpoint_path = checkpoint_dir / f'{experiment_id}_completed.json'
    specification = {'experiment_id': experiment_id, 'model': model_name, 'configuration': configuration, 'feature_names': X.columns.tolist(), 'preprocessing_strategy': preprocessing_strategy, 'imbalance_strategy': imbalance_strategy, 'sampling_strategy': sampling_strategy, 'classification_threshold': 0.5, 'random_state': RANDOM_SEED, 'estimator_parameters': estimator.get_params(deep=False), 'sklearn_version': sklearn.__version__, 'numpy_version': np.__version__, 'pandas_version': pd.__version__, 'fold_assignment_sha256': calculate_sha256(cv_assignment_path), 'partition_assignment_sha256': calculate_sha256(partition_assignment_path), 'module_hashes': {filename: calculate_sha256(SOURCE_DIR / filename) for filename in ['financial_preprocessing.py', 'financial_features.py', 'financial_configurations.py', 'financial_training.py']}, 'development_input_sha256': dataframe_fingerprint(X), 'development_target_sha256': dataframe_fingerprint(y_development)}
    specification = json.loads(json.dumps(specification, allow_nan=False))
    print('\n' + '-' * 75)
    print(experiment_name)
    restored = checkpoint_path.exists()
    if restored:
        saved = json.loads(checkpoint_path.read_text(encoding='utf-8'))
        assert saved['status'] == 'COMPLETED'
        assert saved['specification'] == specification, 'Experiment specification changed.'
        assert calculate_sha256(metrics_path) == saved['fold_metrics_sha256']
        assert calculate_sha256(predictions_path) == saved['oof_predictions_sha256']
        fold_metrics = pd.read_csv(metrics_path, float_precision='round_trip')
        oof_predictions = pd.read_csv(predictions_path, dtype={ID_COLUMN: str}, float_precision='round_trip')
        summary = saved['summary']
        print('Previously completed experiment restored.')
    else:
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter('always', ConvergenceWarning)
            result = training_module.run_cross_validation(estimator=estimator, X=X, y=y_development, cv_splits=cv_splits, configuration=configuration, preprocessing_strategy=preprocessing_strategy, imbalance_strategy=imbalance_strategy, threshold=0.5, random_state=RANDOM_SEED, sampling_strategy=sampling_strategy, experiment_name=experiment_name, verbose=True)
        convergence_warnings = [str(warning.message) for warning in captured if issubclass(warning.category, ConvergenceWarning)]
        other_warnings = [str(warning.message) for warning in captured if not issubclass(warning.category, ConvergenceWarning)]
        fold_metrics = result['fold_metrics'].copy()
        oof_predictions = result['oof_predictions'].copy()
        assert oof_predictions.index.equals(X.index)
        oof_predictions.insert(0, ID_COLUMN, development_df[ID_COLUMN].to_numpy())
        oof_predictions = oof_predictions.reset_index(drop=True)
        summary = {**result['summary'], 'experiment_id': experiment_id, 'convergence_warning_count': len(convergence_warnings), 'convergence_warnings': convergence_warnings, 'other_warning_count': len(other_warnings), 'other_warnings': other_warnings, 'eligible_for_comparison': len(convergence_warnings) == 0}
        if convergence_warnings:
            print('Convergence warnings:', len(convergence_warnings))
        for message in sorted(set(other_warnings)):
            print('Additional warning:', message)
    assert len(fold_metrics) == len(cv_splits)
    assert len(oof_predictions) == len(y_development)
    assert oof_predictions[ID_COLUMN].is_unique
    np.testing.assert_array_equal(oof_predictions[ID_COLUMN].to_numpy(), development_df[ID_COLUMN].to_numpy())
    np.testing.assert_array_equal(oof_predictions['actual_target'].to_numpy(), y_development.to_numpy())
    np.testing.assert_array_equal(oof_predictions['validation_fold'].to_numpy(), validation_fold_assignments)
    probabilities = oof_predictions['stress_probability'].to_numpy()
    assert np.isfinite(probabilities).all()
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    np.testing.assert_array_equal(oof_predictions['predicted_target'].to_numpy(), (probabilities >= 0.5).astype(int))
    verified_metrics = training_module.evaluate_probabilities(oof_predictions['actual_target'], probabilities, threshold=0.5)
    assert np.isclose(verified_metrics['average_precision'], summary['oof_average_precision'], rtol=0, atol=1e-10)
    assert np.isclose(fold_metrics['average_precision'].mean(), summary['cv_mean_average_precision'], rtol=0, atol=1e-10)
    if not restored:
        fold_metrics.to_csv(metrics_path, index=False, float_format='%.17g')
        oof_predictions.to_csv(predictions_path, index=False, float_format='%.17g')
        checkpoint = {'status': 'COMPLETED', 'specification': specification, 'summary': summary, 'fold_metrics_sha256': calculate_sha256(metrics_path), 'oof_predictions_sha256': calculate_sha256(predictions_path), 'timestamp_utc': datetime.now(timezone.utc).isoformat()}
        checkpoint_path.write_text(json.dumps(checkpoint, indent=4, allow_nan=False), encoding='utf-8')
    print(f"Mean CV AP: {summary['cv_mean_average_precision']:.6f}")
    print(f"Mean CV AUC: {summary['cv_mean_roc_auc']:.6f}")
    print(f"OOF AP: {summary['oof_average_precision']:.6f}")
    print('Experiment results persisted.')
    return {'summary': summary, 'fold_metrics': fold_metrics, 'oof_predictions': oof_predictions}
