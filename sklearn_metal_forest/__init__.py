"""Train scikit-learn random forests on the GPU.

* ``RandomForestRegressor`` / ``DecisionTreeRegressor``: bit-identical to
  scikit-learn 1.10.0 (macOS arm64), trees built on the Apple GPU.
* ``HistRandomForestRegressor`` / ``HistDecisionTreeRegressor``: a
  deterministic integer-histogram algorithm whose fitted models are identical
  on every backend (CPU on macOS or Linux, Apple GPU, NVIDIA GPU).
"""

from ._estimators import (DecisionTreeRegressor, HistDecisionTreeRegressor, HistRandomForestRegressor,
                          RandomForestRegressor, Unsupported)

__all__ = ["DecisionTreeRegressor", "RandomForestRegressor", "HistDecisionTreeRegressor",
           "HistRandomForestRegressor", "Unsupported"]
__version__ = "0.2.0.dev0"
