"""Entraînement des modèles et recherche des hyperparamètres."""

from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.model import get_model_and_grid


def build_pipeline(model):
    """Assemble un pipeline composé d'une standardisation puis du modèle.

    Les étapes sont nommées scaler et model, ce dernier nom correspondant au
    préfixe utilisé dans les grilles d'hyperparamètres.

    Args:
        model: estimateur scikit-learn.

    Returns:
        sklearn.pipeline.Pipeline: pipeline non entraîné.
    """
    return Pipeline([("scaler", StandardScaler()), ("model", model)])


def train_model(X_train, y_train, config):
    """Entraîne le modèle en recherchant ses hyperparamètres.

    La recherche utilise une validation croisée adaptée aux séries temporelles,
    dont le nombre de découpages est donné par la configuration.

    Args:
        X_train (pandas.DataFrame): variables explicatives d'entraînement.
        y_train (pandas.Series): cible d'entraînement.
        config (dict): configuration du projet.

    Returns:
        tuple: (best_estimator, best_params) où best_estimator est le pipeline
            entraîné avec les meilleurs hyperparamètres et best_params le
            dictionnaire de ces hyperparamètres.
    """
    model, param_grid = get_model_and_grid(config)
    pipeline = build_pipeline(model)

    cv = TimeSeriesSplit(n_splits=config["model"]["cv_splits"])
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)

    # On retire le préfixe model__ pour des paramètres plus lisibles.
    best_params = {k.replace("model__", "", 1): v for k, v in search.best_params_.items()}
    return search.best_estimator_, best_params
