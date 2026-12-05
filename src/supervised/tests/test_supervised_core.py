import pandas as pd
import numpy as np
import pytest
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis)
from src.supervised.supervised_core import (
    perform_split, get_classifier, train_model, generate_predictions,
    get_metrics_df, compute_roc_data, prepare_features, encode_labels)


def test_perform_split_stratification():
    df = pd.DataFrame({'feature': np.random.rand(100),
                       'built_age': [0] * 70 + [1] * 30})
    y = df['built_age']
    X = df.drop(columns=['built_age'])
    X_train, X_test, y_train, y_test = perform_split(X, y)
    assert len(X_test) == 30

    assert abs(y_train.mean() - 0.30) < 0.05
    assert abs(y_test.mean() - 0.30) < 0.05

    assert len(y_train.unique()) == 2


def test_prepare_features_creates_dummies():
    df = pd.DataFrame({
        "colour": ["red", "blue", "red"],
        "target": [0, 1, 0]
    })
    X, y = prepare_features(df, "target")
    assert "colour_blue" in X.columns
    assert "colour_red" in X.columns
    assert list(y) == [0, 1, 0]


def test_get_classifier_types():

    lda_model = get_classifier('lda')
    assert isinstance(lda_model, LinearDiscriminantAnalysis)
    assert lda_model.priors == [0.5, 0.5]

    qda_model = get_classifier('qda')
    assert isinstance(qda_model, QuadraticDiscriminantAnalysis)
    assert qda_model.priors == [0.5, 0.5]
    logistic_model = get_classifier('logistic')
    assert isinstance(logistic_model, type(get_classifier('logistic')))
    assert logistic_model.get_params()['max_iter'] == 1000
    tree_model = get_classifier('tree')
    assert isinstance(tree_model, type(get_classifier('tree')))
    assert tree_model.get_params()['max_depth'] == 5


def test_get_classifier_raises_value_error_for_unknown_model():
    with pytest.raises(ValueError) as exc_info:
        get_classifier("not_a_real_model")

    assert str(exc_info.value) == "Unknown model_type: not_a_real_model"


def test_train_model_logic():

    X = pd.DataFrame({'feat': [1, 2, 3, 4]})
    y = pd.Series([0, 0, 1, 1])
    clf = LinearDiscriminantAnalysis()

    fitted_clf = train_model(X, y, clf)

    assert hasattr(fitted_clf, 'classes_'), "The model was not fitted."
    assert list(fitted_clf.classes_) == [0, 1]


def test_generate_predictions_shapes():

    X_train = pd.DataFrame({'feat': [1, 2, 3, 4]})
    y_train = pd.Series([0, 0, 1, 1])
    model = LinearDiscriminantAnalysis().fit(X_train, y_train)

    X_new = pd.DataFrame({'feat': [1.5, 3.5]})

    y_pred, y_prob = generate_predictions(X_new, model)

    assert len(y_pred) == 2

    assert y_prob.ndim == 2
    assert y_prob.shape[1] == 2

    assert np.allclose(y_prob.sum(axis=1), 1.0)


def test_generate_predictions_values():

    X = pd.DataFrame({'feat': [1, 2, 3, 4, 5]})
    y = pd.Series([0, 0, 1, 1, 1])
    model = LinearDiscriminantAnalysis().fit(X, y)
    y_pred, y_prob = generate_predictions(X, model)

    assert list(y_pred) == [0, 0, 1, 1, 1]

    assert np.all((y_prob >= 0) & (y_prob <= 1))


def test_get_metrics_df_structure():

    y_true = [0, 1, 0, 1]
    y_pred = [0, 1, 1, 1]
    df_metrics = get_metrics_df(y_true, y_pred)

    assert isinstance(df_metrics, pd.DataFrame)

    expected_rows = ['0', '1', 'accuracy', 'macro avg', 'weighted avg']
    for row in expected_rows:
        assert row in df_metrics.index

    expected_cols = ['precision', 'recall', 'f1-score', 'support']
    for col in expected_cols:
        assert col in df_metrics.columns


def test_get_metrics_df_rounding():

    y_true = [0, 0, 1]
    y_pred = [0, 1, 1]
    df_metrics = get_metrics_df(y_true, y_pred)

    val = df_metrics.loc['macro avg', 'precision']
    assert str(val) == str(round(val, 2))


def test_compute_roc_data_logic():

    y_test = [0, 1, 0, 1]

    y_prob = [0.1, 0.9, 0.2, 0.8]
    result = compute_roc_data(y_test, y_prob)

    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == ['fpr', 'tpr', 'auc']

    assert result['auc'].iloc[0] == 1.0

    assert result['fpr'].iloc[0] == 0.0
    assert result['tpr'].iloc[-1] == 1.0


def test_encode_labels():
    y = ["B", "A", "B"]
    assert list(encode_labels(y)) == [1, 0, 1]
