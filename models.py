"""MAGIC Telescope karşılaştırmasında kullanılan üç sınıflandırıcı."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def build_model(name, config, seed):
    params = config[name]
    if name == "logistic_regression":
        return make_pipeline(StandardScaler(), LogisticRegression(random_state=seed, **params))
    if name == "knn":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(**params))
    if name == "random_forest":
        return RandomForestClassifier(random_state=seed, **params)
    raise ValueError(f"Bilinmeyen model: {name}")
