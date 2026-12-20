"""Train scikit-learn random forests on the Apple GPU with bit-identical results."""

from ._builder import MetalTreeBuilder
from ._estimators import DecisionTreeRegressor, RandomForestRegressor, Unsupported

__all__ = ["DecisionTreeRegressor", "RandomForestRegressor", "MetalTreeBuilder", "Unsupported"]
__version__ = "0.1.0"
