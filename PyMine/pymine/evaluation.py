"""
PyMine Evaluation Module
Provides core evaluation functions for classification and clustering.
Includes human-readable explainability, pseudocode mode, what-if scenarios,
and student-focused verbose logging for transparency.
"""

from collections import Counter
import math

from .utils import check_not_empty, check_consistent_lengths, euclidean_distance

# ---------------------------- Classification Metrics ----------------------------

def accuracy_score(y_true, y_pred):
    correct = sum(yt == yp for yt, yp in zip(y_true, y_pred))
    return correct / len(y_true)

def precision_score(y_true, y_pred, average='macro'):
    labels = set(y_true)
    precisions = []
    for label in labels:
        tp = sum((yt == yp == label) for yt, yp in zip(y_true, y_pred))
        fp = sum((yt != label and yp == label) for yt, yp in zip(y_true, y_pred))
        precisions.append(tp / (tp + fp + 1e-8))
    return sum(precisions) / len(precisions)

def recall_score(y_true, y_pred, average='macro'):
    labels = set(y_true)
    recalls = []
    for label in labels:
        tp = sum((yt == yp == label) for yt, yp in zip(y_true, y_pred))
        fn = sum((yt == label and yp != label) for yt, yp in zip(y_true, y_pred))
        recalls.append(tp / (tp + fn + 1e-8))
    return sum(recalls) / len(recalls)

def f1_score(y_true, y_pred, average='macro'):
    precision = precision_score(y_true, y_pred, average)
    recall = recall_score(y_true, y_pred, average)
    return 2 * precision * recall / (precision + recall + 1e-8)

def confusion_matrix(y_true, y_pred):
    labels = sorted(set(y_true + y_pred))
    matrix = {label: {l: 0 for l in labels} for label in labels}
    for yt, yp in zip(y_true, y_pred):
        matrix[yt][yp] += 1
    return matrix

# ---------------------------- Clustering Metrics ----------------------------

def silhouette_score(X, labels):
    """
    计算轮廓系数 (Silhouette Coefficient)

    Args:
        X: 特征矩阵，二维列表
        labels: 聚类标签列表

    Returns:
        float: 平均轮廓系数，范围 [-1, 1]，值越大聚类效果越好
    """
    check_not_empty(X, "特征矩阵")
    check_consistent_lengths(X, labels)

    n = len(X)
    scores = []
    for i in range(n):
        xi = X[i]
        label_i = labels[i]
        same_cluster = [X[j] for j in range(n) if labels[j] == label_i and j != i]
        other_cluster_labels = set(labels) - {label_i}

        if not same_cluster or not other_cluster_labels:
            scores.append(0)
            continue

        a = sum(euclidean_distance(xi, xj) for xj in same_cluster) / len(same_cluster)

        b_values = []
        for other_label in other_cluster_labels:
            other_points = [X[j] for j in range(n) if labels[j] == other_label]
            if other_points:
                b_dist = sum(euclidean_distance(xi, xj) for xj in other_points) / len(other_points)
                b_values.append(b_dist)

        b = min(b_values) if b_values else float('inf')
        score = (b - a) / max(a, b) if max(a, b) > 0 else 0
        scores.append(score)

    return sum(scores) / len(scores)


def calinski_harabasz_index(X, labels):
    """
    计算 Calinski-Harabasz 指数（方差比准则）

    该指标衡量类间离散度与类内离散度的比值。值越大，聚类效果越好。

    Args:
        X: 特征矩阵，二维列表
        labels: 聚类标签列表

    Returns:
        float: Calinski-Harabasz 指数，值越大聚类效果越好

    公式:
        CH = (BGSS / (k - 1)) / (WGSS / (n - k))
        其中 BGSS 是类间平方和，WGSS 是类内平方和
    """
    check_not_empty(X, "特征矩阵")
    check_consistent_lengths(X, labels)

    n_samples = len(X)
    n_clusters = len(set(labels))

    if n_clusters <= 1 or n_clusters >= n_samples:
        return 0.0

    # 计算全局均值
    n_features = len(X[0])
    global_mean = [sum(X[i][j] for i in range(n_samples)) / n_samples for j in range(n_features)]

    # 计算类间离散度 (Between-cluster Sum of Squares, BGSS)
    bgss = 0.0
    cluster_means = {}

    for k in set(labels):
        cluster_points = [X[i] for i in range(n_samples) if labels[i] == k]
        n_k = len(cluster_points)
        if n_k == 0:
            continue

        # 计算该簇的均值
        cluster_mean = [
            sum(cluster_points[i][j] for i in range(n_k)) / n_k
            for j in range(n_features)
        ]
        cluster_means[k] = cluster_mean

        # 类间平方和贡献
        diff_squared = sum((cluster_mean[j] - global_mean[j]) ** 2 for j in range(n_features))
        bgss += n_k * diff_squared

    # 计算类内离散度 (Within-cluster Sum of Squares, WGSS)
    wgss = 0.0
    for i in range(n_samples):
        k = labels[i]
        if k in cluster_means:
            diff_squared = sum((X[i][j] - cluster_means[k][j]) ** 2 for j in range(n_features))
            wgss += diff_squared

    if wgss == 0:
        return 0.0

    # CH 指数 = (BGSS / (k - 1)) / (WGSS / (n - k))
    return (bgss / (n_clusters - 1)) / (wgss / (n_samples - n_clusters))


def inertia(X, labels, centroids):
    """
    计算聚类惯性（组内平方和 WCSS, Within-Cluster Sum of Squares）

    衡量所有样本到其所属簇质心的距离平方和。值越小，簇内样本越紧密。

    Args:
        X: 特征矩阵，二维列表
        labels: 聚类标签列表
        centroids: 质心列表，每个质心是特征值列表

    Returns:
        float: 惯性值（WCSS）
    """
    check_not_empty(X, "特征矩阵")
    check_consistent_lengths(X, labels)

    return sum(euclidean_distance(X[i], centroids[labels[i]]) ** 2 for i in range(len(X)))

# ---------------------------- Explainable Interface ----------------------------

def explain_confusion(y_true, y_pred, mode='text'):
    cm = confusion_matrix(y_true, y_pred)
    if mode == 'pseudocode':
        return "IF predicted == actual THEN True ELSE Error"
    lines = ["Confusion Matrix:"]
    for actual in cm:
        row = [f"{actual}"] + [f"{cm[actual][pred]}" for pred in cm[actual]]
        lines.append("\t".join(row))
    return "\n".join(lines)


def explain_score(y_true, y_pred, mode='text'):
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    if mode == 'pseudocode':
        return "Compute TP, FP, FN, TN from predictions\nThen calculate precision, recall, and F1-score"
    return (
        f"Accuracy: {acc:.2f}\n"
        f"Precision: {prec:.2f}\n"
        f"Recall: {rec:.2f}\n"
        f"F1 Score: {f1:.2f}"
    )

# ---------------------------- What-if Analysis ----------------------------

def what_if_change_prediction(y_true, y_pred, index, new_prediction):
    original = y_pred[index]
    y_pred[index] = new_prediction
    new_cm = confusion_matrix(y_true, y_pred)
    y_pred[index] = original  # revert
    return new_cm

 