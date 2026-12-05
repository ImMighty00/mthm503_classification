import pandas as pd
import numpy as np
import pytest
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from scipy.cluster.hierarchy import linkage
from sklearn.preprocessing import StandardScaler
from src.unsupervised.unsupervised_core import (
    scale_data,
    run_kmeans,
    compute_linkage,
    plot_cluster_scatter,
    get_cluster_labels,
    project_pca,
)


def test_project_pca_dimensions():

    data = np.random.rand(10, 4)
    df = pd.DataFrame(data, columns=['feat1', 'feat2', 'feat3', 'feat4'])

    result = project_pca(df, n_components=2)

    assert isinstance(result, pd.DataFrame)
    assert result.shape == (10, 2), "Output should have 10 rows and 2 columns."
    assert list(result.columns) == ['PC1', 'PC2']

    assert all(result.index == df.index)


def test_project_pca_variance():

    x = np.linspace(0, 10, 50)
    df = pd.DataFrame({
        'var1': x,
        'var2': x + np.random.normal(0, 0.1, 50),
        'var3': np.random.normal(0, 5, 50)
    })
    result = project_pca(df, n_components=2)

    assert result['PC1'].std() > result['PC2'].std()


def test_scale_data_integrity():
    df = pd.DataFrame({
        'A': [10, 20, 30],
        'B': [1, 2, 3],
        'C': ['text', 'only', 'here']
    })
    scaler, scaled_df = scale_data(df)

    assert isinstance(scaler, StandardScaler)
    assert isinstance(scaled_df, pd.DataFrame)

    assert list(scaled_df.columns) == ['A', 'B']

    assert scaled_df['A'].mean() == pytest.approx(0)

    assert scaled_df['A'].std() == pytest.approx(1.225, rel=1e-2)

    assert all(scaled_df.index == df.index)


def test_run_kmeans_labels():
    data = np.array([[1, 2], [1, 3], [10, 12], [10, 13]])
    k = 2
    model = run_kmeans(data, k)
    assert isinstance(model, KMeans)
    assert len(np.unique(model.labels_)) == k

    assert model.labels_[0] == model.labels_[1]
    assert model.labels_[2] == model.labels_[3]


def test_compute_linkage_shape():

    data = np.array([[1, 1], [1.1, 1.1], [5, 5], [10, 10]])
    Z = compute_linkage(data)

    assert Z.shape == (3, 4)

    assert int(Z[0, 0]) == 0
    assert int(Z[0, 1]) == 1


def test_plot_cluster_scatter_elements():

    df_pca = pd.DataFrame({
        'PC1': [1, 2, 5, 6],
        'PC2': [1, 1, 5, 5]
    })
    labels = [0, 0, 1, 1]
    fig = plot_cluster_scatter(df_pca, labels)

    assert isinstance(fig, plt.Figure)

    ax = fig.get_axes()[0]

    assert ax.get_xlabel() == 'Principal Component 1'
    assert ax.get_ylabel() == 'Principal Component 2'

    assert ax.get_legend() is not None
    assert ax.get_legend().get_title().get_text() == "Clusters"
    plt.close(fig)


def test_get_cluster_labels_threshold():

    data = np.array([[1, 1], [1.1, 1.1], [5, 5], [10, 10]])
    Z = linkage(data, method='ward')
    print(Z)

    labels_low = get_cluster_labels(Z, height=1)
    assert len(np.unique(labels_low)) == 3

    labels_high = get_cluster_labels(Z, height=14)
    assert len(np.unique(labels_high)) == 1

    assert len(labels_low) == 4
