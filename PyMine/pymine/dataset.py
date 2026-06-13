"""
PyMine Dataset Module
---------------------
提供统一的 Dataset 类封装特征矩阵和标签，支持：
- 列名索引（字典式访问）
- 行切片
- Train-Test 分割
- 标准化/归一化
- NumPy 互操作桥接

此类为可选便利层，所有算法仍接受原始 list[list] 输入。
"""

from collections import Counter

from .utils import (
    check_2d, check_not_empty, check_consistent_lengths,
    check_numerical
)
from .exceptions import DimensionMismatchError, DataValidationError


class Dataset:
    """
    统一数据集封装，支持特征矩阵和标签的结构化管理。

    Attributes:
        feature_names (list[str]): 特征名称列表
        target_name (str): 目标变量名称
    """

    def __init__(self, X, y=None, feature_names=None, target_name="target"):
        """
        初始化 Dataset

        Args:
            X (list[list]): 特征矩阵（二维列表）
            y (list, optional): 标签列表
            feature_names (list[str], optional): 特征名称列表，
                默认自动生成 'feature_0', 'feature_1', ...
            target_name (str): 目标变量名称，默认 'target'

        Raises:
            DataValidationError: X 为空或不是二维结构
            DimensionMismatchError: 特征名称数量与特征维度不匹配，
                或 X 与 y 样本数不一致
        """
        check_not_empty(X, "特征矩阵")
        check_2d(X)

        if y is not None:
            check_consistent_lengths(X, y)

        # 深拷贝以防止外部修改
        self._X = [row[:] for row in X]
        self._y = y[:] if y is not None else None

        n_features = len(X[0])

        # 生成默认特征名
        if feature_names is None:
            self._feature_names = [f"feature_{i}" for i in range(n_features)]
        else:
            if len(feature_names) != n_features:
                raise DimensionMismatchError(
                    f"特征名称数量 ({len(feature_names)}) 与特征维度 ({n_features}) 不匹配"
                )
            # 检查名称唯一性
            if len(set(feature_names)) != len(feature_names):
                raise DataValidationError("特征名称必须唯一，不允许重复")
            self._feature_names = list(feature_names)

        self._target_name = target_name

    # ==========================
    # 索引操作
    # ==========================

    def __getitem__(self, key):
        """
        支持多种索引方式:
        - 字符串: 按列名访问单列（如 ds['sepal_length']）
        - 字符串列表: 选择多列（如 ds[['a', 'b']]）
        - 整数: 访问单行（如 ds[0]）
        - 切片: 行切片（如 ds[0:5]）
        """
        if isinstance(key, str):
            # 单列访问
            if key == self._target_name:
                if self._y is None:
                    raise KeyError(f"数据集没有目标变量 '{self._target_name}'")
                return self._y[:]
            if key not in self._feature_names:
                raise KeyError(f"特征 '{key}' 不存在。可用特征: {self._feature_names}")
            col_idx = self._feature_names.index(key)
            return [row[col_idx] for row in self._X]

        elif isinstance(key, list):
            # 多列选择
            if all(isinstance(k, str) for k in key):
                for k in key:
                    if k not in self._feature_names:
                        raise KeyError(f"特征 '{k}' 不存在。可用特征: {self._feature_names}")
                indices = [self._feature_names.index(k) for k in key]
                new_X = [[row[i] for i in indices] for row in self._X]
                return Dataset(new_X, self._y, key, self._target_name)
            else:
                raise TypeError("列名列表中的所有元素必须是字符串")

        elif isinstance(key, slice):
            # 行切片
            new_X = self._X[key]
            new_y = self._y[key] if self._y is not None else None
            return Dataset(new_X, new_y, self._feature_names, self._target_name)

        elif isinstance(key, int):
            # 单行（返回原始列表副本）
            return self._X[key][:]

        raise TypeError(f"不支持的索引类型: {type(key).__name__}。"
                        f"请使用字符串(列名)、整数(行号)、切片(行范围)或字符串列表(多列选择)")

    def __len__(self):
        """返回样本数量"""
        return len(self._X)

    def __repr__(self):
        n_features = len(self._feature_names)
        has_labels = "yes" if self._y is not None else "no"
        return (f"Dataset(samples={len(self._X)}, features={n_features}, "
                f"has_labels={has_labels})")

    # ==========================
    # 属性访问
    # ==========================

    @property
    def feature_names(self):
        """特征名称列表（只读副本）"""
        return self._feature_names[:]

    @property
    def target_name(self):
        """目标变量名称"""
        return self._target_name

    @property
    def X(self):
        """特征矩阵（只读副本）"""
        return [row[:] for row in self._X]

    @property
    def y(self):
        """标签列表（只读副本）"""
        return self._y[:] if self._y is not None else None

    @property
    def n_samples(self):
        """样本数量"""
        return len(self._X)

    @property
    def n_features(self):
        """特征数量"""
        return len(self._feature_names)

    # ==========================
    # 数据操作
    # ==========================

    def train_test_split(self, test_size=0.2, random_state=None, stratify=False):
        """
        分割训练集和测试集

        Args:
            test_size (float): 测试集比例，默认 0.2
            random_state (int, optional): 随机种子，用于结果可重复
            stratify (bool): 是否分层抽样（保持类别分布比例），默认 False

        Returns:
            tuple: (train_dataset, test_dataset)
        """
        import random

        if not 0 < test_size < 1:
            raise DataValidationError(f"test_size 必须在 (0, 1) 范围内，收到 {test_size}")

        rng = random.Random(random_state)
        indices = list(range(len(self._X)))

        if stratify and self._y is not None:
            # 分层抽样: 按类别分组后分别采样
            label_groups = {}
            for i, label in enumerate(self._y):
                if label not in label_groups:
                    label_groups[label] = []
                label_groups[label].append(i)

            train_indices = []
            test_indices = []

            for label, group_indices in label_groups.items():
                rng.shuffle(group_indices)
                n_test = max(1, int(len(group_indices) * test_size))
                test_indices.extend(group_indices[:n_test])
                train_indices.extend(group_indices[n_test:])
        else:
            rng.shuffle(indices)
            split_idx = int(len(indices) * (1 - test_size))
            train_indices = indices[:split_idx]
            test_indices = indices[split_idx:]

        train_X = [self._X[i] for i in train_indices]
        test_X = [self._X[i] for i in test_indices]
        train_y = [self._y[i] for i in train_indices] if self._y else None
        test_y = [self._y[i] for i in test_indices] if self._y else None

        return (
            Dataset(train_X, train_y, self._feature_names, self._target_name),
            Dataset(test_X, test_y, self._feature_names, self._target_name)
        )

    def standardize(self, columns=None):
        """
        Z-score 标准化（均值为 0，标准差为 1）

        对指定列进行标准化处理: x' = (x - mean) / std

        Args:
            columns (list[str], optional): 要标准化的列名列表，
                None 表示所有特征列

        Returns:
            Dataset: 标准化后的新数据集（原始数据不变）
        """
        if columns is None:
            columns = self._feature_names

        new_X = [row[:] for row in self._X]

        for col_name in columns:
            if col_name not in self._feature_names:
                raise KeyError(f"特征 '{col_name}' 不存在。可用特征: {self._feature_names}")
            col_idx = self._feature_names.index(col_name)
            col_values = [row[col_idx] for row in new_X]

            mean = sum(col_values) / len(col_values)
            variance = sum((v - mean) ** 2 for v in col_values) / len(col_values)
            std = variance ** 0.5
            std = std if std > 1e-10 else 1e-10  # 避免除零

            for row in new_X:
                row[col_idx] = (row[col_idx] - mean) / std

        return Dataset(new_X, self._y, self._feature_names, self._target_name)

    def normalize(self, columns=None):
        """
        Min-Max 归一化到 [0, 1]

        对指定列进行归一化: x' = (x - min) / (max - min)

        Args:
            columns (list[str], optional): 要归一化的列名列表，
                None 表示所有特征列

        Returns:
            Dataset: 归一化后的新数据集（原始数据不变）
        """
        if columns is None:
            columns = self._feature_names

        new_X = [row[:] for row in self._X]

        for col_name in columns:
            if col_name not in self._feature_names:
                raise KeyError(f"特征 '{col_name}' 不存在。可用特征: {self._feature_names}")
            col_idx = self._feature_names.index(col_name)
            col_values = [row[col_idx] for row in new_X]

            min_val = min(col_values)
            max_val = max(col_values)
            range_val = max_val - min_val if (max_val - min_val) > 1e-10 else 1e-10

            for row in new_X:
                row[col_idx] = (row[col_idx] - min_val) / range_val

        return Dataset(new_X, self._y, self._feature_names, self._target_name)

    # ==========================
    # 数据导出
    # ==========================

    def to_numpy(self):
        """
        转换为 NumPy 数组（需要安装 NumPy）

        Returns:
            tuple: (X_array, y_array) 或 (X_array,) 如果没有标签

        Raises:
            PyMineError: 未安装 NumPy
        """
        try:
            import numpy as np
        except ImportError:
            from .exceptions import PyMineError
            raise PyMineError(
                "to_numpy() 需要安装 NumPy。请运行: pip install numpy"
            )

        X_array = np.array(self._X)
        if self._y is not None:
            y_array = np.array(self._y)
            return X_array, y_array
        return (X_array,)

    @classmethod
    def from_numpy(cls, X, y=None, feature_names=None, target_name="target"):
        """
        从 NumPy 数组创建 Dataset

        Args:
            X: NumPy 特征数组（二维）
            y: NumPy 标签数组（可选）
            feature_names (list[str], optional): 特征名称
            target_name (str): 目标变量名称

        Returns:
            Dataset: 新的 Dataset 实例
        """
        X_list = X.tolist() if hasattr(X, 'tolist') else [list(row) for row in X]
        y_list = None
        if y is not None:
            y_list = y.tolist() if hasattr(y, 'tolist') else list(y)
        return cls(X_list, y_list, feature_names, target_name)

    def to_lists(self):
        """
        返回纯 Python 列表格式

        Returns:
            tuple: (X, y) 如果存在标签，否则 (X,)
        """
        if self._y is not None:
            return [row[:] for row in self._X], self._y[:]
        return ([row[:] for row in self._X],)

    # ==========================
    # 信息展示
    # ==========================

    def describe(self):
        """
        返回数据集的统计描述

        Returns:
            dict: 包含样本数、特征数、特征名称、标签分布等信息
        """
        stats = {
            "n_samples": len(self._X),
            "n_features": len(self._feature_names),
            "feature_names": self._feature_names[:],
            "has_labels": self._y is not None
        }
        if self._y is not None:
            label_counts = Counter(self._y)
            stats["label_distribution"] = dict(label_counts)
            stats["n_unique_labels"] = len(label_counts)
            stats["target_name"] = self._target_name

        # 每列的统计信息
        feature_stats = {}
        for j, name in enumerate(self._feature_names):
            col = [row[j] for row in self._X]
            feature_stats[name] = {
                "min": min(col),
                "max": max(col),
                "mean": sum(col) / len(col),
            }
        stats["feature_stats"] = feature_stats

        return stats

    def head(self, n=5):
        """
        返回前 n 行数据

        Args:
            n (int): 行数，默认 5

        Returns:
            Dataset: 包含前 n 行的子集
        """
        return self[:min(n, len(self._X))]

    def __str__(self):
        lines = [repr(self)]
        lines.append(f"  Features: {', '.join(self._feature_names[:5])}"
                     + ("..." if len(self._feature_names) > 5 else ""))
        if self._y is not None:
            unique_labels = sorted(set(self._y))
            label_str = str(unique_labels[:5])
            if len(unique_labels) > 5:
                label_str = label_str[:-1] + ", ...]"
            lines.append(f"  Labels: {label_str}")
        return "\n".join(lines)
