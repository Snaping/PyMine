"""
PyMine Classifiers Module
--------------------------
This module implements interpretable, educational-first classifiers with explainability,
teaching-mode verbosity, what-if analysis, and pseudocode insights.

Included Models:
- DecisionTreeClassifier
- NaiveBayesClassifier
- LogisticRegressionClassifier
- KNNClassifier

Core Features:
- BaseClassifier interface
- .explain(x), .explain_prediction(y), .what_if(x, changes)
- Teaching mode for verbose step-by-step insights
"""

import math
from collections import Counter, defaultdict

from .utils import (
    check_2d, check_not_empty, check_consistent_lengths,
    check_numerical, check_fitted, validate_parameter,
    entropy as calc_entropy, gini as calc_gini
)

class BaseClassifier:
    def fit(self, X, y): raise NotImplementedError
    def predict(self, X): raise NotImplementedError
    def predict_proba(self, X): raise NotImplementedError
    def score(self, X, y):
        preds = self.predict(X)
        return sum(p == t for p, t in zip(preds, y)) / len(y)
    def explain(self, x, **kwargs): raise NotImplementedError
    def explain_prediction(self, y): raise NotImplementedError
    def what_if(self, x_dict, changes_dict):
        """
        Perform what-if analysis by modifying features in x_dict.
        Accepts: x_dict = {feature_idx: value}
                changes_dict = {feature_idx: new_value}
        Returns prediction before and after change.
        """
        # Convert dict to list based on number of features
        x = [0] * self.n_features
        for idx, val in x_dict.items():
            x[idx] = val
        x_changed = x.copy()
        for idx, val in changes_dict.items():
            x_changed[idx] = val

        original = self.predict([x])[0]
        changed = self.predict([x_changed])[0]
        return {
            "original_input": x,
            "changed_input": x_changed,
            "original_prediction": original,
            "new_prediction": changed,
            "changed": original != changed
        }


# ----------------------
# DECISION TREE CLASSIFIER
# ----------------------
class TreeNode:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

    def is_leaf(self): return self.value is not None

class DecisionTreeClassifier(BaseClassifier):
    """
    决策树分类器

    支持 C4.5 风格的信息增益比特征选择，以及完整的预剪枝参数。

    Args:
        max_depth (int): 最大树深度，默认 5
        min_samples_split (int): 节点分裂所需的最小样本数，默认 2
        min_samples_leaf (int): 叶节点所需的最小样本数，默认 1
        criterion (str): 不纯度准则，'entropy'（默认）或 'gini'
        mode (str, optional): 教学模式，'student' 启用详细输出
    """

    def __init__(self, max_depth=5, min_samples_split=2, min_samples_leaf=1,
                 criterion='entropy', mode=None):
        from .exceptions import InvalidParameterError

        validate_parameter(max_depth, 'max_depth', valid_range=(1, float('inf')), valid_types=(int,))
        validate_parameter(min_samples_split, 'min_samples_split', valid_range=(2, float('inf')), valid_types=(int,))
        validate_parameter(min_samples_leaf, 'min_samples_leaf', valid_range=(1, float('inf')), valid_types=(int,))

        if criterion not in ('entropy', 'gini'):
            raise InvalidParameterError(
                f"criterion 必须是 'entropy' 或 'gini'，收到 '{criterion}'"
            )

        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.criterion = criterion
        self.mode = mode
        self.root = None
        self.n_features = None
        self.classes = None
        self._fitted = False

    def _impurity(self, y):
        """计算不纯度（根据 criterion 选择 entropy 或 gini）"""
        if self.criterion == 'entropy':
            return calc_entropy(y)
        return calc_gini(y)

    def _info_gain_ratio(self, y_parent, left_y, right_y, feature_values, threshold):
        """
        计算信息增益比 (Gain Ratio)

        信息增益比 = 信息增益 / 分裂信息
        这减少了对取值较多特征的偏向。

        Args:
            y_parent: 父节点标签列表
            left_y: 左子节点标签列表
            right_y: 右子节点标签列表
            feature_values: 当前特征在当前节点的所有值
            threshold: 分裂阈值

        Returns:
            float: 信息增益比，如果分裂信息为零则返回 -1
        """
        n = len(y_parent)
        parent_impurity = self._impurity(y_parent)
        left_impurity = self._impurity(left_y)
        right_impurity = self._impurity(right_y)

        # 信息增益
        info_gain = parent_impurity - (
            len(left_y) / n * left_impurity + len(right_y) / n * right_impurity
        )

        # 分裂信息 (Split Information)
        n_left = sum(1 for v in feature_values if v <= threshold)
        n_right = n - n_left

        if n_left == 0 or n_right == 0:
            return -1

        p_left = n_left / n
        p_right = n_right / n

        split_info = -(p_left * math.log2(p_left) + p_right * math.log2(p_right))

        # 避免除以零
        if split_info < 1e-10:
            return -1

        return info_gain / split_info

    def _best_split(self, X, y, indices):
        """
        寻找最佳分裂点（基于索引操作，避免数据复制）

        Args:
            X: 完整特征矩阵（引用）
            y: 完整标签列表（引用）
            indices: 当前节点的样本索引列表

        Returns:
            tuple: (feature_index, threshold) 或 (None, None) 如果没有有效分裂
        """
        best_ratio = -1
        best_feat, best_thresh = None, None

        n_features = len(X[0])

        for feat in range(n_features):
            # 提取当前节点的特征值
            feature_values = [X[i][feat] for i in indices]
            thresholds = set(feature_values)

            for t in thresholds:
                left_indices = [i for i in indices if X[i][feat] <= t]
                right_indices = [i for i in indices if X[i][feat] > t]

                # 检查 min_samples_leaf 约束
                if len(left_indices) < self.min_samples_leaf or len(right_indices) < self.min_samples_leaf:
                    continue

                left_y = [y[i] for i in left_indices]
                right_y = [y[i] for i in right_indices]
                y_subset = [y[i] for i in indices]

                ratio = self._info_gain_ratio(y_subset, left_y, right_y, feature_values, t)

                if ratio > best_ratio:
                    best_ratio = ratio
                    best_feat = feat
                    best_thresh = t

        return best_feat, best_thresh

    def _build(self, X, y, indices, depth):
        """
        递归构建树（基于索引，避免复制 X, y）

        Args:
            X: 完整特征矩阵（引用）
            y: 完整标签列表（引用）
            indices: 当前节点的样本索引列表
            depth: 当前深度

        Returns:
            TreeNode: 构建的节点
        """
        # 停止条件 1: 达到最大深度
        # 停止条件 2: 样本数不足 min_samples_split
        # 停止条件 3: 所有标签相同
        if (depth >= self.max_depth or
            len(indices) < self.min_samples_split or
            len(set(y[i] for i in indices)) == 1):
            y_subset = [y[i] for i in indices]
            return TreeNode(value=Counter(y_subset).most_common(1)[0][0])

        feat, thresh = self._best_split(X, y, indices)

        # 停止条件 4: 找不到有效分裂
        if feat is None:
            y_subset = [y[i] for i in indices]
            return TreeNode(value=Counter(y_subset).most_common(1)[0][0])

        left_indices = [i for i in indices if X[i][feat] <= thresh]
        right_indices = [i for i in indices if X[i][feat] > thresh]

        left = self._build(X, y, left_indices, depth + 1)
        right = self._build(X, y, right_indices, depth + 1)

        return TreeNode(feat, thresh, left, right)

    def fit(self, X, y):
        """
        训练决策树

        Args:
            X (list[list[float]]): 特征矩阵
            y (list): 标签列表

        Raises:
            DataValidationError: X 为空或不是二维结构
            DimensionMismatchError: X 与 y 样本数不一致
        """
        check_not_empty(X, "特征矩阵")
        check_2d(X)
        check_consistent_lengths(X, y)

        self.n_features = len(X[0])
        self.classes = sorted(set(y))
        indices = list(range(len(X)))
        self.root = self._build(X, y, indices, 0)
        self._fitted = True

    def _predict_node(self, x, node):
        if node.is_leaf(): return node.value
        if self.mode == 'student':
            print(f"If feature[{node.feature}] <= {node.threshold} → {'left' if x[node.feature] <= node.threshold else 'right'}")
        return self._predict_node(x, node.left if x[node.feature] <= node.threshold else node.right)

    def predict(self, X):
        """
        预测标签

        Args:
            X (list[list[float]]): 特征矩阵

        Returns:
            list: 预测标签列表

        Raises:
            NotFittedError: 模型未训练
        """
        check_fitted(self, 'predict')
        return [self._predict_node(x, self.root) for x in X]

    def explain(self, x, mode='logic'):
        """
        解释单个样本的预测路径

        Args:
            x (list[float]): 单个样本
            mode (str): 'logic'（默认）返回 (feature, threshold, value) 元组列表;
                        'pseudocode' 返回可读伪代码

        Returns:
            list: 决策路径信息
        """
        check_fitted(self, 'explain')
        node = self.root
        explanation = []
        while not node.is_leaf():
            if mode == 'pseudocode':
                direction = 'left' if x[node.feature] <= node.threshold else 'right'
                explanation.append(f"If feature[{node.feature}] <= {node.threshold} → go {direction}")
            else:
                explanation.append((node.feature, node.threshold, x[node.feature]))
            node = node.left if x[node.feature] <= node.threshold else node.right
        explanation.append(f"Predict: {node.value}")
        return explanation

    def explain_prediction(self, y_hat):
        """
        找出所有导致特定预测结果的决策路径

        Args:
            y_hat: 目标预测标签

        Returns:
            list: 所有到达该标签的路径列表
        """
        check_fitted(self, 'explain_prediction')
        result = []
        def trace(node, path):
            if node.is_leaf():
                if node.value == y_hat:
                    result.append(path[:])
                return
            path.append((node.feature, node.threshold, 'left'))
            trace(node.left, path)
            path.pop()
            path.append((node.feature, node.threshold, 'right'))
            trace(node.right, path)
            path.pop()
        trace(self.root, [])
        return result

# ----------------------
# NAIVE BAYES CLASSIFIER
# ----------------------
class NaiveBayesClassifier(BaseClassifier):
    """
    朴素贝叶斯分类器（分类特征版本）

    使用拉普拉斯平滑处理未见过的特征值。

    Args:
        alpha (float): 拉普拉斯平滑参数，默认 1.0
    """
    def __init__(self, alpha=1.0):
        self.alpha = alpha  # Laplace smoothing
        self.classes = None
        self.class_probs = None
        self.feature_probs = None
        self._fitted = False

    def fit(self, X, y):
        """
        训练朴素贝叶斯模型

        Args:
            X (list[list]): 特征矩阵
            y (list): 标签列表

        Raises:
            DataValidationError: X 为空或不是二维结构
            DimensionMismatchError: X 与 y 样本数不一致
        """
        import numpy as np

        check_not_empty(X, "特征矩阵")
        check_2d(X)
        check_consistent_lengths(X, y)

        X = np.array(X)
        y = np.array(y)
        self.classes = np.unique(y).tolist()
        self.class_probs = {c: float(np.sum(y == c) / len(y)) for c in self.classes}
        self.feature_probs = {}

        for c in self.classes:
            self.feature_probs[c] = {}
            X_c = X[y == c]

            for feat in range(X.shape[1]):
                col = X_c[:, feat]
                values, counts = np.unique(col, return_counts=True)
                total = counts.sum()
                probs = {}

                for val in np.unique(X[:, feat]):  # All possible values
                    count = counts[values.tolist().index(val)] if val in values else 0
                    probs[val] = (count + self.alpha) / (total + self.alpha * len(np.unique(X[:, feat])))

                self.feature_probs[c][feat] = probs

        self._fitted = True

    def predict(self, X):
        """
        预测标签

        Args:
            X (list[list]): 特征矩阵

        Returns:
            list: 预测标签列表

        Raises:
            NotFittedError: 模型未训练
        """
        check_fitted(self, 'predict')
        return [self._predict_one(x) for x in X]

    def _predict_one(self, x):
        scores = {}
        for c in self.classes:
            prob = self.class_probs[c]
            for i, val in enumerate(x):
                prob *= self.feature_probs[c][i].get(val, 1e-6)
            scores[c] = prob
        return max(scores, key=scores.get)

    def explain(self, x):
        """
        解释单个样本的各类别概率

        Args:
            x (list): 单个样本

        Returns:
            dict: 各类别的先验概率和特征条件概率
        """
        check_fitted(self, 'explain')
        explanation = {}
        for c in self.classes:
            probs = [self.feature_probs[c][i].get(val, 1e-6) for i, val in enumerate(x)]
            explanation[c] = (self.class_probs[c], probs)
        return explanation

    def explain_prediction(self, y_hat):
        """解释导致某预测结果的典型特征模式"""
        return f"Typical feature values leading to '{y_hat}' would have high conditional probabilities for that class."

# ----------------------
# LOGISTIC REGRESSION CLASSIFIER
# ----------------------
class LogisticRegressionClassifier(BaseClassifier):
    """
    逻辑回归分类器（二分类）

    使用随机梯度下降训练。

    Args:
        lr (float): 学习率，默认 0.1
        epochs (int): 训练轮数，默认 100
    """
    def __init__(self, lr=0.1, epochs=100):
        self.lr = lr
        self.epochs = epochs
        self.weights = None
        self.n_features = None
        self._fitted = False

    def fit(self, X, y):
        """
        训练逻辑回归模型

        Args:
            X (list[list[float]]): 特征矩阵
            y (list[int]): 二分类标签（0 或 1）

        Raises:
            DataValidationError: X 为空或不是二维结构
            DimensionMismatchError: X 与 y 样本数不一致
        """
        check_not_empty(X, "特征矩阵")
        check_2d(X)
        check_consistent_lengths(X, y)

        self.n_features = len(X[0])
        self.weights = [0.0] * (self.n_features + 1)  # Bias + features
        for _ in range(self.epochs):
            for xi, yi in zip(X, y):
                pred = self._sigmoid(self._linear(xi))
                error = yi - pred
                self.weights[0] += self.lr * error  # bias
                for j in range(len(xi)):
                    self.weights[j+1] += self.lr * error * xi[j]

        self._fitted = True

    def _linear(self, x):
        return self.weights[0] + sum(w*xj for w, xj in zip(self.weights[1:], x))

    def _sigmoid(self, z):
        # 防止溢出
        z = max(-500, min(500, z))
        return 1 / (1 + math.exp(-z))

    def predict(self, X):
        """
        预测标签

        Args:
            X (list[list[float]]): 特征矩阵

        Returns:
            list[int]: 预测标签列表（0 或 1）

        Raises:
            NotFittedError: 模型未训练
        """
        check_fitted(self, 'predict')
        return [int(self._sigmoid(self._linear(x)) >= 0.5) for x in X]

    def explain(self, x):
        """
        解释单个样本的预测过程

        Args:
            x (list[float]): 单个样本

        Returns:
            tuple: (权重字典, 线性组合与 sigmoid 的描述字符串)
        """
        check_fitted(self, 'explain')
        z = self._linear(x)
        return {f"w{i}": w for i, w in enumerate(self.weights)}, f"z = {z:.4f} → sigmoid = {self._sigmoid(z):.4f}"

    def explain_prediction(self, y_hat):
        """解释导致某预测结果的典型特征模式"""
        return f"Prediction of {y_hat} typically occurs when linear combination w·x {'>' if y_hat==1 else '<'} 0"

# ----------------------
# K-NEAREST NEIGHBORS
# ----------------------
class KNNClassifier(BaseClassifier):
    """
    K 近邻分类器

    惰性学习器：训练时仅存储数据，预测时计算距离。

    Args:
        k (int): 近邻数量，默认 3
    """
    def __init__(self, k=3):
        validate_parameter(k, 'k', valid_range=(1, float('inf')), valid_types=(int,))
        self.k = k
        self.X_train = None
        self.y_train = None
        self.n_features = None
        self._fitted = False

    def fit(self, X, y):
        """
        存储训练数据

        Args:
            X (list[list[float]]): 特征矩阵
            y (list): 标签列表

        Raises:
            DataValidationError: X 为空或不是二维结构
            DimensionMismatchError: X 与 y 样本数不一致
        """
        check_not_empty(X, "特征矩阵")
        check_2d(X)
        check_consistent_lengths(X, y)

        self.X_train = [row[:] for row in X]  # 深拷贝，防止外部修改
        self.y_train = y[:]
        self.n_features = len(X[0])
        self._fitted = True

    def predict(self, X):
        """
        预测标签

        Args:
            X (list[list[float]]): 特征矩阵

        Returns:
            list: 预测标签列表

        Raises:
            NotFittedError: 模型未训练
        """
        check_fitted(self, 'predict')
        return [self._predict_one(x) for x in X]

    def _predict_one(self, x):
        dists = [(self._euclidean(x, x_train), y) for x_train, y in zip(self.X_train, self.y_train)]
        top_k = sorted(dists)[:self.k]
        labels = [y for _, y in top_k]
        return Counter(labels).most_common(1)[0][0]

    def _euclidean(self, a, b):
        return math.sqrt(sum((ai - bi)**2 for ai, bi in zip(a, b)))

    def explain(self, x):
        """
        解释单个样本的 K 近邻信息

        Args:
            x (list[float]): 单个样本

        Returns:
            list[tuple]: (距离, 标签) 元组列表，按距离排序
        """
        check_fitted(self, 'explain')
        dists = [(self._euclidean(x, x_train), y) for x_train, y in zip(self.X_train, self.y_train)]
        return sorted(dists)[:self.k]

    def explain_prediction(self, y_hat):
        """解释 KNN 的预测机制"""
        return f"Class '{y_hat}' is chosen by majority among closest {self.k} neighbors."


