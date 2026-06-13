"""
PyMine Exceptions Module
-------------------------
定义 PyMine 库的统一异常体系。所有公开 API 在输入校验失败时
抛出这些异常，便于上层精确捕获和处理。

异常层级:
    PyMineError (基类)
    ├── DataValidationError      — 数据类型、格式、空值等问题
    ├── DimensionMismatchError   — 维度不一致
    ├── NotFittedError           — 模型未训练就调用预测/解释
    ├── ConvergenceError         — 算法未能在限定次数内收敛
    └── InvalidParameterError    — 参数值无效
"""


class PyMineError(Exception):
    """PyMine 库所有异常的基类。

    捕获此异常可统一处理 PyMine 引发的所有错误:
        try:
            model.fit(X, y)
        except PyMineError as e:
            print(f"PyMine 错误: {e}")
    """
    pass


class DataValidationError(PyMineError):
    """输入数据不符合要求（类型、格式、空值等）。

    示例:
        - X 中包含非数值类型
        - X 不是二维结构
        - 数据集为空
    """
    pass


class DimensionMismatchError(PyMineError):
    """维度不匹配。

    示例:
        - X 与 y 的样本数不一致
        - 特征名称数量与特征维度不匹配
        - 预测时输入维度与训练时不同
    """
    pass


class NotFittedError(PyMineError):
    """在调用 predict / explain 等方法前未先调用 fit。

    示例:
        model = DecisionTreeClassifier()
        model.predict(X)  # 抛出 NotFittedError
    """
    pass


class ConvergenceError(PyMineError):
    """算法在最大迭代次数内未能收敛。

    示例:
        - K-Means 在 max_iters 次迭代后质心仍在大幅移动
        - 逻辑回归梯度下降未收敛
    """
    pass


class InvalidParameterError(PyMineError):
    """参数值无效。

    示例:
        - k 大于样本数
        - max_depth 为负数
        - criterion 不是有效选项
    """
    pass
