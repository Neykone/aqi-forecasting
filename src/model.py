"""Définition des modèles et du baseline de persistance."""

import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor


def get_model_and_grid(config):
    """Construit l'estimateur demandé et sa grille d'hyperparamètres.

    Le type de modèle et les grilles sont lus dans la section model de la
    configuration. Les clés de la grille sont préfixées par model__ car
    l'estimateur est utilisé dans un Pipeline.

    Args:
        config (dict): configuration du projet.

    Returns:
        tuple: (model, param_grid) où model est un estimateur scikit-learn non
            entraîné et param_grid un dictionnaire d'espaces de recherche.
    """
    mcfg = config["model"]
    model_type = mcfg["type"]
    seed = mcfg.get("random_state", 42)

    models = {
        "linear": LinearRegression(),
        "ridge": Ridge(random_state=seed),
        "lasso": Lasso(random_state=seed, max_iter=10000),
        "decision_tree": DecisionTreeRegressor(random_state=seed),
        "random_forest": RandomForestRegressor(random_state=seed, n_jobs=-1),
        "knn": KNeighborsRegressor(),
    }
    if model_type not in models:
        raise ValueError(
            f"Modèle inconnu : {model_type}. Choix possibles : {list(models)}"
        )

    # La régression linéaire n'a pas d'hyperparamètre : grille vide.
    raw_grid = (mcfg.get("hyperparameters") or {}).get(model_type) or {}
    param_grid = {f"model__{name}": list(values) for name, values in raw_grid.items()}

    return models[model_type], param_grid


def persistence_baseline(X, target_column="AQI"):
    """Prédit l'AQI du jour suivant en recopiant l'AQI du jour courant.

    Référence imposée par le sujet, à laquelle les modèles sont comparés.

    Args:
        X (pandas.DataFrame): variables explicatives contenant l'AQI du jour courant.
        target_column (str): nom de la colonne de l'AQI du jour courant.

    Returns:
        numpy.ndarray: prédictions du baseline.
    """
    if target_column not in X.columns:
        raise ValueError(
            f"Colonne '{target_column}' absente de X : le baseline de "
            "persistance a besoin de l'AQI du jour courant."
        )
    return X[target_column].to_numpy()
