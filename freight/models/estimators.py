from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from freight import SEED


def estimator(family, parameter):
    imputer = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    if family == "ridge":
        return make_pipeline(imputer, StandardScaler(), Ridge(alpha=float(parameter)))
    return make_pipeline(
        imputer,
        HistGradientBoostingRegressor(
            max_iter=120,
            max_leaf_nodes=int(parameter),
            min_samples_leaf=35,
            learning_rate=0.05,
            l2_regularization=10,
            random_state=SEED,
            early_stopping=False,
        ),
    )
