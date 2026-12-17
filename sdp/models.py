"""Ön işleme hattı ve sınıflandırıcı tanımları."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


def get_models(seed: int) -> dict:
    """Her model için (tahminci, ölçekleme gerekli mi) çiftini döndürür.

    Sınıf dengesizliği nedeniyle tüm modellerde sınıf ağırlığı kullanılır.
    """
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, class_weight="balanced"), True),
        "Decision Tree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=seed), False),
        "Random Forest": (
            RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                                   random_state=seed, n_jobs=-1), False),
        "SVM": (
            SVC(kernel="rbf", probability=True, class_weight="balanced",
                random_state=seed), True),
    }


def build_pipeline(X_train: pd.DataFrame, estimator, scale: bool) -> Pipeline:
    """Ön işleme ve modeli tek hatta birleştirir.

    Hat yalnızca eğitim verisine fit edildiği için veri sızıntısı oluşmaz.
    """
    numeric = X_train.select_dtypes(include=[np.number]).columns.tolist()
    categorical = [c for c in X_train.columns if c not in numeric]
    transformers = []

    if numeric:
        # Eksik sayısal değerler medyanla doldurulur.
        steps = [("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
        if scale:
            steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(steps), numeric))

    if categorical:
        # Eksik kategoriler en sık değerle doldurulur, ardından one-hot kodlanır.
        steps = [
            ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
        transformers.append(("cat", Pipeline(steps), categorical))

    return Pipeline([
        ("preprocess", ColumnTransformer(transformers, sparse_threshold=0)),
        ("remove_constant", VarianceThreshold()),  # sabit öznitelikleri eler
        ("model", estimator),
    ])
