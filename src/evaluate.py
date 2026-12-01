
"""Calcul des métriques et comparaison avec le baseline de persistance."""

from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score


def compute_metrics(y_true, y_pred):
    """Calcule les métriques de régression entre valeurs réelles et prédites.

    Args:
        y_true (array-like): valeurs réelles de l'AQI du jour suivant.
        y_pred (array-like): valeurs prédites.

    Returns:
        dict: dictionnaire contenant les clés mae, rmse et r2.
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2
    }


def print_metrics(name, metrics):
    """Affiche les métriques d'un modèle sur une ligne lisible.

    Args:
        name (str): nom du modèle ou du baseline.
        metrics (dict): dictionnaire renvoyé par compute_metrics.
    """
    print(f"{name} | MAE: {metrics['mae']:.2f} | RMSE: {metrics['rmse']:.2f} | R2: {metrics['r2']:.2f}")


def compare_with_baseline(model_metrics, baseline_metrics):
    """Mesure l'écart de performance entre un modèle et le baseline.

    Args:
        model_metrics (dict): métriques du modèle.
        baseline_metrics (dict): métriques du baseline de persistance.

    Returns:
        float: amélioration relative de la MAE en pourcentage, positive lorsque
            le modèle fait mieux que le baseline.
    """
    model_mae = model_metrics["mae"]
    baseline_mae = baseline_metrics["mae"]

    if baseline_mae == 0:
        return float("nan")

    improvement = ((baseline_mae - model_mae) / baseline_mae) * 100

    return improvement
