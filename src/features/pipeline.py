"""
Feature Enginnering
Stateless feature engineering followed by training-only learned preprocessing.
This is one of the most important files in the ML implementation.
"""

import numpy as np  # Vectorized logarithms and cyclic features avoid per-row Python loops.
import pandas as pd  # Named columns keep feature selection reviewable.
from sklearn.base import BaseEstimator, TransformerMixin  # These base classes make a custom transformer compatible with Pipeline.
from sklearn.compose import ColumnTransformer  # Different column types require different transformations.
from sklearn.impute import SimpleImputer  # Missing-value replacement is learned only when fit runs on training rows.
from sklearn.pipeline import Pipeline  # Pipelines reuse the exact same transformations at scoring time.
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # Encoding creates categories; scaling stabilizes LR and neural optimization.
from src.data.pipeline import PREDICTORS  # Share the explicit raw-feature allowlist with data and inference code.

#Before the classifier uses it, we transform it.
class TransactionFeatures(TransformerMixin, BaseEstimator):
    """Build deterministic amount/time features without learning from labels or rows.

    fit/transform follow the scikit-learn interface. The fixed class is explicitly
    allowed during skops loading; uploaded arbitrary model classes are not trusted.
    """

    def fit(self, X: pd.DataFrame, y=None):
        """Return self; this transformation has no statistics to learn from X or y."""
        self.feature_names_in_ = np.asarray(PREDICTORS, dtype=object)  # Store only the declared input names, never target information.
        self.n_features_in_ = len(PREDICTORS)  # Expose the usual sklearn fitted-estimator metadata.
        return self  # Returning self enables estimator chaining, similar to a fluent C# API.

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return fresh engineered columns; missing optional values survive to imputation."""
        data = X.loc[:, list(PREDICTORS)].copy()  # Projection drops extra context/label fields even when a caller includes them.
        data["type"] = data["type"].astype(object).where(data["type"].notna(), np.nan)  # Normalize pandas missing strings for sklearn.
        data["log_amount"] = np.log1p(data["amount"].astype(float))  # Compress right-skewed amounts without requiring a positive minimum.
        hour = data["step"].astype(float) % 24  # Synthetic hourly position is available before scoring, unlike post-event balances.
        data["hour_sin"] = np.sin(2 * np.pi * hour / 24)  # Sine represents cyclic proximity across the midnight boundary.
        data["hour_cos"] = np.cos(2 * np.pi * hour / 24)  # Cosine distinguishes hours that have the same sine.
        return data.drop(columns=["amount"])  # Keep only the log version to avoid redundant high-magnitude amount features.

"""
#One-hot encoding -- We convert transaction categories into numerical indicators.
| Type | CASH_IN | CASH_OUT | PAYMENT | TRANSFER | DEBIT |

| CASH_OUT | 0   | 1      | 0         | 0        | 0      |
| PAYMENT  | 0   | 0      | 1         | 0        | 0      |
| TRANSFER | 0   | 0      | 0         | 1        | 0 |

Transformation 4 — Scaling and imputation
We use:
- SimpleImputer for missing-value handling.
- StandardScaler for Logistic Regression and neural network numerical inputs.
- OneHotEncoder for categorical inputs.
- ColumnTransformer to apply different transformations to different columns.
- Pipeline to combine these operations.
The same fitted transformations are reused during prediction.
"""
def make_preprocessor(scale: bool = True) -> Pipeline:
    """Return an unfitted feature/encoding pipeline; scale numeric inputs for LR/MLP."""
    numerical = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]  # Medians resist outliers and are learned from train only.
    if scale:  # Trees do not need scaling; linear and neural optimizers benefit from similar input scales.
        numerical.append(("scale", StandardScaler()))  # The scaler's means/variances come only from Pipeline.fit's input.
    categorical = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="MISSING")), ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])  # Future categories do not crash inference or change the learned feature layout.
    columns = ColumnTransformer([("numeric", Pipeline(numerical), ["step", "log_amount", "hour_sin", "hour_cos"]), ("category", categorical, ["type"])], remainder="drop")  # Omit every undeclared column by construction.
    return Pipeline([("engineer", TransactionFeatures()), ("columns", columns)])  # fit-transform learns preprocessing once, then transform reuses it.
