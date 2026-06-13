# PyMine 重构快速参考指南

## 新增功能速查

### 1. Dataset 类

```python
from pymine import Dataset

# 创建
ds = Dataset(X, y, feature_names=['a', 'b', 'c'], target_name='label')

# 索引
col = ds['a']              # 单列
subset = ds[['a', 'b']]    # 多列
row = ds[0]                # 单行
slice = ds[:10]            # 行切片

# 分割
train, test = ds.train_test_split(test_size=0.2, random_state=42, stratify=True)

# 预处理
ds_std = ds.standardize()
ds_norm = ds.normalize()

# NumPy 互操作
X_np, y_np = ds.to_numpy()
ds = Dataset.from_numpy(X_np, y_np)

# 信息
print(ds.describe())
```

### 2. 决策树增强

```python
from pymine import DecisionTreeClassifier

# 完整参数
dt = DecisionTreeClassifier(
    max_depth=5,              # 最大深度
    min_samples_split=5,      # 节点分裂最小样本数（现已生效）
    min_samples_leaf=2,       # 叶节点最小样本数（新增）
    criterion='entropy',      # 'entropy' 或 'gini'（新增）
    mode='student'
)

# 自动校验输入
dt.fit(X, y)  # 自动检查 X, y 格式和维度

# 使用信息增益比（自动，无需配置）
# 减少对取值较多特征的偏向
```

### 3. K-Means 增强

```python
from pymine import KMeans, elbow_method, silhouette_score, calinski_harabasz_index

# 完整参数
km = KMeans(
    k=3,
    max_iters=100,
    tol=1e-4,              # 收敛阈值（新增）
    init='kmeans++',       # 'kmeans++' 或 'random'（新增）
    n_init=10,             # 多次运行取最优（新增）
    random_state=42,       # 随机种子（新增）
    verbose=True
)

km.fit(X)

# 访问结果
print(km.inertia_)   # WCSS
print(km.n_iter_)    # 实际迭代次数
print(km.labels_)    # 簇标签

# 肘部法选 K
result = elbow_method(X, range(2, 11), random_state=42)
print(f"推荐 K: {result['recommended_k']}")

# 评估
sil = silhouette_score(X, km.labels_)
ch = calinski_harabasz_index(X, km.labels_)
```

### 4. 异常处理

```python
from pymine import (
    PyMineError,
    DataValidationError,
    DimensionMismatchError,
    NotFittedError,
    ConvergenceError,
    InvalidParameterError
)

try:
    dt = DecisionTreeClassifier(max_depth=-1)
except InvalidParameterError as e:
    print(f"参数错误: {e}")

try:
    dt.fit(X, y_wrong_length)
except DimensionMismatchError as e:
    print(f"维度错误: {e}")

try:
    dt.predict(X_test)  # 未训练
except NotFittedError as e:
    print(f"未训练: {e}")

# 捕获所有 PyMine 异常
try:
    # ...
except PyMineError as e:
    print(f"PyMine 错误: {e}")
```

## 向后兼容性

所有旧代码继续有效：

```python
# 旧代码（仍然有效）
dt = DecisionTreeClassifier(max_depth=5)
dt.fit(X, y)
predictions = dt.predict(X_test)

km = KMeans(k=3)
km.fit(X)
labels = km.labels_
```

## 关键改进

| 功能 | 旧版 | 新版 |
|------|------|------|
| 决策树特征选择 | 信息增益 | 信息增益比（C4.5） |
| 决策树 min_samples_split | 死代码 | 已实现 |
| 决策树 min_samples_leaf | 不存在 | 新增 |
| 决策树 criterion | 仅 entropy | entropy/gini |
| 决策树内存 | O(N×depth) | O(N) |
| K-Means 收敛 | np.allclose | 纯 Python tol |
| K-Means 初始化 | 随机 | K-Means++（默认） |
| K-Means 可重复 | 不支持 | random_state |
| K-Means 多次运行 | 不支持 | n_init |
| K-Means 惯性 | 不跟踪 | inertia_ 属性 |
| 聚类评估 | 仅 silhouette | + Calinski-Harabasz |
| 选 K | 手动 | elbow_method() |
| 异常处理 | ValueError | PyMineError 体系 |
| 输入校验 | 无 | 自动校验 |
| 未训练检查 | 无 | NotFittedError |

## 迁移指南

### 无需迁移

你的现有代码无需任何修改即可继续运行。

### 可选迁移（获得新功能）

```python
# 旧代码
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
dt = DecisionTreeClassifier(max_depth=5)
dt.fit(X_train, y_train)

# 新代码（使用 Dataset）
from pymine import Dataset

ds = Dataset(X, y)
train, test = ds.train_test_split(test_size=0.2, random_state=42)
X_train, y_train = train.to_lists()
X_test, y_test = test.to_lists()

dt = DecisionTreeClassifier(max_depth=5, min_samples_leaf=3)
dt.fit(X_train, y_train)
```

```python
# 旧代码
km = KMeans(k=3, max_iters=100)
km.fit(X)

# 新代码（使用增强功能）
km = KMeans(k=3, init='kmeans++', tol=1e-4, random_state=42)
km.fit(X)
print(f"Inertia: {km.inertia_}, Iterations: {km.n_iter_}")
```

## 常见问题

**Q: 我的旧代码会报错吗？**
A: 不会。所有改动向后兼容。

**Q: K-Means 结果和以前不一样？**
A: 默认使用 K-Means++ 初始化，结果更好但不同。如需旧行为：`init='random'`

**Q: 必须使用 Dataset 吗？**
A: 不必。Dataset 是可选便利层，所有算法仍接受 `list[list]`。

**Q: 需要安装 NumPy 吗？**
A: 核心功能不需要。仅 `to_numpy()`/`from_numpy()` 和 NaiveBayes 需要 NumPy。

**Q: 如何捕获所有 PyMine 错误？**
A: `except PyMineError as e:` 可捕获所有 PyMine 异常。

## 完整文档

查看 `REFACTORING_SUMMARY.md` 获取完整详情和示例。
