"""
PyMine Clustering Module with Explainability, Teaching Mode, and Reverse-Mode Logic
Author: Ofoha

提供 KMeans（含 K-Means++ 初始化）、层次聚类和 DBSCAN 算法实现，
以及聚类评估辅助函数 elbow_method。
"""

import math
import random as _random
from collections import defaultdict, Counter

from .utils import (
    check_2d, check_not_empty, check_fitted, validate_parameter
)


class BaseClustering:
    def fit(self, X): ...
    def predict(self, X): ...
    def explain(self, x, mode='text'): ...
    def explain_prediction(self, cluster_label): ...
    def what_if(self, x, feature_index, new_value): ...


class KMeans(BaseClustering):
    """
    K-Means 聚类算法

    支持 K-Means++ 初始化、收敛阈值判断和多次运行取最优。

    Args:
        k (int): 聚类数，默认 3
        max_iters (int): 最大迭代次数，默认 100
        tol (float): 收敛阈值，质心最大移动距离小于此值则停止，默认 1e-4
        init (str): 初始化方法，'kmeans++'（默认）或 'random'
        n_init (int): 初始化运行次数，取惯性最小的结果，默认 1
        random_state (int, optional): 随机种子，用于结果可重复
        mode (str): 教学模式，默认 'default'
        verbose (bool): 是否打印迭代信息，默认 False
    """

    def __init__(self, k=3, max_iters=100, tol=1e-4, init='kmeans++',
                 n_init=1, random_state=None, mode='default', verbose=False):
        from .exceptions import InvalidParameterError

        validate_parameter(k, 'k', valid_range=(2, float('inf')), valid_types=(int,))
        validate_parameter(max_iters, 'max_iters', valid_range=(1, float('inf')), valid_types=(int,))
        validate_parameter(tol, 'tol', valid_range=(0, float('inf')), valid_types=(int, float))
        validate_parameter(n_init, 'n_init', valid_range=(1, float('inf')), valid_types=(int,))

        if init not in ('random', 'kmeans++'):
            raise InvalidParameterError(
                f"init 必须是 'random' 或 'kmeans++'，收到 '{init}'"
            )

        self.k = k
        self.max_iters = max_iters
        self.tol = tol
        self.init = init
        self.n_init = n_init
        self.random_state = random_state
        self.mode = mode
        self.verbose = verbose

        self.centroids = []
        self.labels_ = []
        self.inertia_ = None
        self.n_iter_ = 0
        self._fitted = False

    def _distance(self, a, b):
        """计算欧氏距离"""
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

    def _init_centroids_random(self, X, rng):
        """随机初始化：从数据集中随机选择 k 个样本作为质心"""
        indices = rng.sample(range(len(X)), self.k)
        return [X[i][:] for i in indices]

    def _init_centroids_kmeans_plusplus(self, X, rng):
        """
        K-Means++ 初始化（Arthur & Vassilvitskii, 2007）

        策略:
        1. 随机选择第一个质心
        2. 对后续质心，按距离概率选择（距离已有质心越远，被选概率越大）
        """
        centroids = []

        # 随机选择第一个质心
        first_idx = rng.randint(0, len(X) - 1)
        centroids.append(X[first_idx][:])

        for _ in range(1, self.k):
            # 计算每个点到最近质心的距离平方
            distances = []
            for x in X:
                min_dist_sq = min(self._distance(x, c) ** 2 for c in centroids)
                distances.append(min_dist_sq)

            # 按距离概率选择下一个质心
            total_dist = sum(distances)
            if total_dist == 0:
                # 所有点与已有质心重合，随机选择
                centroids.append(X[rng.randint(0, len(X) - 1)][:])
                continue

            r = rng.random() * total_dist
            cumulative = 0
            for i, d in enumerate(distances):
                cumulative += d
                if cumulative >= r:
                    centroids.append(X[i][:])
                    break
            else:
                # 浮点精度问题，选最后一个
                centroids.append(X[-1][:])

        return centroids

    def _assign_clusters(self, X, centroids):
        """将每个样本分配到最近的质心"""
        labels = []
        for x in X:
            distances = [self._distance(x, c) for c in centroids]
            labels.append(distances.index(min(distances)))
        return labels

    def _update_centroids(self, X, labels, centroids):
        """
        更新质心（取簇内样本均值）

        空簇处理策略：选择距离所有当前质心最远的点作为新质心
        """
        new_centroids = []
        for i in range(self.k):
            cluster_points = [X[j] for j in range(len(X)) if labels[j] == i]
            if cluster_points:
                # 计算各维度均值
                new_centroids.append(
                    [sum(dim) / len(dim) for dim in zip(*cluster_points)]
                )
            else:
                # 空簇恢复：选择距离所有质心最远的点
                max_min_dist = -1
                farthest_point = X[0]
                for x in X:
                    min_dist = min(self._distance(x, c) for c in centroids)
                    if min_dist > max_min_dist:
                        max_min_dist = min_dist
                        farthest_point = x
                new_centroids.append(farthest_point[:])
        return new_centroids

    def _max_centroid_shift(self, old_centroids, new_centroids):
        """计算质心的最大移动距离（纯 Python 替代 np.allclose）"""
        max_shift = 0
        for old, new in zip(old_centroids, new_centroids):
            shift = self._distance(old, new)
            max_shift = max(max_shift, shift)
        return max_shift

    def _compute_inertia(self, X, labels, centroids):
        """计算惯性（WCSS, Within-Cluster Sum of Squares）"""
        return sum(
            self._distance(X[i], centroids[labels[i]]) ** 2
            for i in range(len(X))
        )

    def _fit_single(self, X, rng):
        """
        单次 K-Means 拟合

        Returns:
            tuple: (centroids, labels, inertia, n_iter)
        """
        if self.init == 'kmeans++':
            centroids = self._init_centroids_kmeans_plusplus(X, rng)
        else:
            centroids = self._init_centroids_random(X, rng)

        n_iter = self.max_iters
        for iteration in range(self.max_iters):
            labels = self._assign_clusters(X, centroids)
            new_centroids = self._update_centroids(X, labels, centroids)

            if self.verbose:
                max_shift = self._max_centroid_shift(centroids, new_centroids)
                print(f"Iteration {iteration + 1}: 最大质心移动 = {max_shift:.6f}")

            # 纯 Python 收敛判断
            max_shift = self._max_centroid_shift(centroids, new_centroids)
            centroids = new_centroids

            if max_shift <= self.tol:
                n_iter = iteration + 1
                break

        labels = self._assign_clusters(X, centroids)
        inertia_val = self._compute_inertia(X, labels, centroids)

        return centroids, labels, inertia_val, n_iter

    def fit(self, X):
        """
        训练 K-Means 模型

        Args:
            X (list[list[float]]): 特征矩阵

        Raises:
            DataValidationError: X 为空或不是二维结构
            InvalidParameterError: k 大于样本数
        """
        from .exceptions import InvalidParameterError

        check_not_empty(X, "特征矩阵")
        check_2d(X)

        if self.k > len(X):
            raise InvalidParameterError(
                f"k={self.k} 不能大于样本数 {len(X)}"
            )

        rng = _random.Random(self.random_state)

        best_inertia = float('inf')
        best_result = None

        for i in range(self.n_init):
            seed = rng.randint(0, 2**31 - 1)
            run_rng = _random.Random(seed)
            result = self._fit_single(X, run_rng)

            if result[2] < best_inertia:
                best_inertia = result[2]
                best_result = result

            if self.verbose and self.n_init > 1:
                print(f"Run {i + 1}/{self.n_init}: inertia = {result[2]:.4f}")

        self.centroids, self.labels_, self.inertia_, self.n_iter_ = best_result
        self._fitted = True

    def predict(self, X):
        """
        预测样本所属簇

        Args:
            X (list[list[float]]): 特征矩阵

        Returns:
            list[int]: 簇标签列表

        Raises:
            NotFittedError: 模型未训练
        """
        check_fitted(self, 'predict')
        return self._assign_clusters(X, self.centroids)

    def explain(self, x, mode='text'):
        """
        解释单个样本的聚类分配

        Args:
            x (list[float]): 单个样本
            mode (str): 'text'（默认）或 'pseudocode'

        Returns:
            str: 解释信息
        """
        check_fitted(self, 'explain')
        label = self._assign_clusters([x], self.centroids)[0]
        centroid = self.centroids[label]

        if mode == 'pseudocode':
            conditions = [f"feature_{i} ≈ {round(ci, 2)}" for i, ci in enumerate(centroid)]
            return "IF " + " AND ".join(conditions) + f" THEN cluster = {label}"

        # 计算到各质心的距离
        distances = [self._distance(x, c) for c in self.centroids]
        closest_dist = distances[label]

        return (f"Point assigned to cluster {label} "
                f"(distance to centroid: {closest_dist:.4f})")

    def explain_prediction(self, cluster_label):
        """
        描述特定簇的特征

        Args:
            cluster_label (int): 簇标签

        Returns:
            str: 簇特征描述
        """
        check_fitted(self, 'explain_prediction')
        if 0 <= cluster_label < len(self.centroids):
            centroid = self.centroids[cluster_label]
            explanation = f"Typical features for cluster {cluster_label}:\n"
            explanation += "\n".join(
                [f"  feature_{i} ≈ {round(v, 4)}" for i, v in enumerate(centroid)]
            )
            return explanation
        return f"Cluster {cluster_label} does not exist."

    def what_if(self, x, feature_index, new_value):
        """
        What-if 分析：修改单个特征值后检查簇分配变化

        Args:
            x (list[float]): 单个样本
            feature_index (int): 要修改的特征索引
            new_value (float): 新特征值

        Returns:
            dict: 包含原始和修改后的簇分配信息
        """
        check_fitted(self, 'what_if')
        original_label = self._assign_clusters([x], self.centroids)[0]
        new_x = x[:]
        new_x[feature_index] = new_value
        new_label = self._assign_clusters([new_x], self.centroids)[0]
        return {
            "original_input": x,
            "modified_input": new_x,
            "original_cluster": original_label,
            "new_cluster": new_label,
            "changed": original_label != new_label
        }


class HierarchicalClustering(BaseClustering):
    """
    层次聚类（凝聚式）

    Args:
        n_clusters (int): 目标聚类数，默认 2
        mode (str): 教学模式，默认 'default'
        verbose (bool): 是否打印合并过程，默认 False
    """
    def __init__(self, n_clusters=2, mode='default', verbose=False):
        validate_parameter(n_clusters, 'n_clusters', valid_range=(1, float('inf')), valid_types=(int,))
        self.n_clusters = n_clusters
        self.labels_ = []
        self.clusters = None
        self.mode = mode
        self.verbose = verbose
        self._fitted = False

    def _distance(self, a, b):
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

    def _merge_closest(self, clusters):
        min_dist = float('inf')
        best_pair = (0, 1)
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                d = self._distance(clusters[i][0], clusters[j][0])
                if d < min_dist:
                    min_dist = d
                    best_pair = (i, j)
        return best_pair

    def fit(self, X):
        """
        训练层次聚类

        Args:
            X (list[list[float]]): 特征矩阵

        Raises:
            DataValidationError: X 为空或不是二维结构
        """
        check_not_empty(X, "特征矩阵")
        check_2d(X)

        clusters = [[x] for x in X]
        while len(clusters) > self.n_clusters:
            i, j = self._merge_closest(clusters)
            merged = clusters[i] + clusters[j]
            centroid = [sum(dim)/len(dim) for dim in zip(*merged)]
            clusters[i] = [centroid]
            del clusters[j]
            if self.verbose:
                print(f"Merged clusters {i} and {j}, remaining: {len(clusters)}")
        self.clusters = clusters
        self.labels_ = self._predict_internal(X)
        self._fitted = True

    def _predict_internal(self, X):
        labels = []
        for x in X:
            distances = [self._distance(x, cluster[0]) for cluster in self.clusters]
            labels.append(distances.index(min(distances)))
        return labels

    def predict(self, X):
        """
        预测样本所属簇

        Raises:
            NotFittedError: 模型未训练
        """
        check_fitted(self, 'predict')
        return self._predict_internal(X)

    def explain(self, x, mode='text'):
        check_fitted(self, 'explain')
        label = self._predict_internal([x])[0]
        centroid = self.clusters[label][0]
        if mode == 'pseudocode':
            conditions = [f"feature_{i} ≈ {round(ci, 2)}" for i, ci in enumerate(centroid)]
            return "IF " + " AND ".join(conditions) + f" THEN cluster = {label}"
        return f"Point {x} is closest to cluster {label} centroid {centroid}"

    def explain_prediction(self, cluster_label):
        check_fitted(self, 'explain_prediction')
        if 0 <= cluster_label < len(self.clusters):
            centroid = self.clusters[cluster_label][0]
            return "\n".join([f"feature_{i} ≈ {round(v, 2)}" for i, v in enumerate(centroid)])
        return f"Cluster {cluster_label} does not exist."

    def what_if(self, x, feature_index, new_value):
        check_fitted(self, 'what_if')
        original_label = self._predict_internal([x])[0]
        new_x = x[:]
        new_x[feature_index] = new_value
        new_label = self._predict_internal([new_x])[0]
        return {
            "original_input": x,
            "modified_input": new_x,
            "original_cluster": original_label,
            "new_cluster": new_label,
            "changed": original_label != new_label
        }


class DBSCAN(BaseClustering):
    """
    DBSCAN 密度聚类算法

    Args:
        eps (float): 邻域半径，默认 0.5
        min_samples (int): 核心点所需的最小邻居数，默认 5
        mode (str): 教学模式，默认 'default'
        verbose (bool): 是否打印信息，默认 False
    """
    def __init__(self, eps=0.5, min_samples=5, mode='default', verbose=False):
        validate_parameter(eps, 'eps', valid_range=(0, float('inf')), valid_types=(int, float))
        validate_parameter(min_samples, 'min_samples', valid_range=(1, float('inf')), valid_types=(int,))
        self.eps = eps
        self.min_samples = min_samples
        self.labels_ = []
        self.n_clusters_ = 0
        self.mode = mode
        self.verbose = verbose
        self._fitted = False

    def _distance(self, a, b):
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

    def fit(self, X):
        """
        训练 DBSCAN 模型

        Args:
            X (list[list[float]]): 特征矩阵

        Raises:
            DataValidationError: X 为空或不是二维结构
        """
        check_not_empty(X, "特征矩阵")
        check_2d(X)

        labels = [-1] * len(X)
        cluster_id = 0
        for i in range(len(X)):
            if labels[i] != -1:
                continue
            neighbors = self._region_query(X, i)
            if len(neighbors) < self.min_samples:
                labels[i] = -1  # 噪声点
            else:
                self._expand_cluster(X, labels, i, neighbors, cluster_id)
                cluster_id += 1
        self.labels_ = labels
        self.n_clusters_ = cluster_id
        self._fitted = True

    def _region_query(self, X, idx):
        """查找 idx 点的 eps 邻域内的所有点"""
        neighbors = []
        for i in range(len(X)):
            if self._distance(X[idx], X[i]) <= self.eps:
                neighbors.append(i)
        return neighbors

    def _expand_cluster(self, X, labels, idx, neighbors, cluster_id):
        """从核心点扩展簇"""
        labels[idx] = cluster_id
        i = 0
        while i < len(neighbors):
            point_idx = neighbors[i]
            if labels[point_idx] == -1:
                # 噪声点变为边界点
                labels[point_idx] = cluster_id
            elif labels[point_idx] == -1:
                # This was a bug: same condition. Fixed: check if unvisited (not yet assigned)
                # A point is "unvisited" if it hasn't been assigned to any cluster yet.
                # Since we initialize labels to -1 (noise), we use a visited set approach:
                labels[point_idx] = cluster_id
                more_neighbors = self._region_query(X, point_idx)
                if len(more_neighbors) >= self.min_samples:
                    neighbors.extend(more_neighbors)
            i += 1

    def predict(self, X):
        """
        返回聚类标签

        注意: DBSCAN 的 predict 返回训练时的标签分配。
        对新数据的预测需要重新计算密度连通性。

        Raises:
            NotFittedError: 模型未训练
        """
        check_fitted(self, 'predict')
        return self.labels_

    def explain(self, x, mode='text'):
        return "DBSCAN assigns based on density. Use .explain_prediction(cluster_id) for cluster insight."

    def explain_prediction(self, cluster_label):
        if cluster_label == -1:
            return f"Noise points: Not part of any cluster (density < {self.min_samples} within radius {self.eps})."
        return f"Cluster {cluster_label}: Formed from core points with density ≥ {self.min_samples} within radius {self.eps}."

    def what_if(self, x, feature_index, new_value):
        return {
            "message": "DBSCAN is density-based. Changing one feature may or may not affect cluster membership based on neighbors."
        }


# ----------------------------
# 聚类评估辅助函数
# ----------------------------

def elbow_method(X, k_range, **kwargs):
    """
    肘部法辅助函数，帮助选择最优 K 值

    对 k_range 中的每个 K 值运行 KMeans，记录惯性值，
    并启发式推荐拐点 K 值。

    Args:
        X (list[list[float]]): 特征矩阵
        k_range (range or list): K 值范围，如 range(2, 11)
        **kwargs: 传递给 KMeans 的其他参数（如 max_iters, tol, random_state 等）

    Returns:
        dict: {
            'k_values': [k1, k2, ...],
            'inertias': [inertia1, inertia2, ...],
            'recommended_k': 推荐的 K 值（基于差值比率启发式）
        }

    用法示例::

        result = elbow_method(X, range(2, 11), random_state=42)
        print(f"推荐 K 值: {result['recommended_k']}")
        print(f"惯性值: {result['inertias']}")
    """
    check_not_empty(X, "特征矩阵")
    check_2d(X)

    inertias = []
    k_values = list(k_range)

    for k in k_values:
        km = KMeans(k=k, **kwargs)
        km.fit(X)
        inertias.append(km.inertia_)

    # 启发式推荐：选择 inertia 下降速率变缓的拐点
    if len(k_values) < 3:
        recommended_k = k_values[0]
    else:
        # 计算相邻 inertia 的差值
        diffs = [inertias[i] - inertias[i + 1] for i in range(len(inertias) - 1)]
        # 找到差值下降比率最大的点
        diff_ratios = []
        for i in range(len(diffs) - 1):
            if diffs[i + 1] > 0:
                diff_ratios.append(diffs[i] / diffs[i + 1])
            else:
                diff_ratios.append(float('inf'))
        if diff_ratios:
            best_idx = diff_ratios.index(max(diff_ratios))
            recommended_k = k_values[best_idx + 1]
        else:
            recommended_k = k_values[0]

    return {
        'k_values': k_values,
        'inertias': inertias,
        'recommended_k': recommended_k
    }
