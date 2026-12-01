"""Script de test et d'inférence, indépendant de l'entraînement.

Charge le modèle déjà enregistré et montre son utilisation sur de nouveaux
exemples. Ne relance pas l'entraînement.

    python test.py
    python test.py --config configs/config.yaml --n 5
"""

import argparse

from src.data import get_city_series
from src.evaluate import compute_metrics, print_metrics
from src.model import persistence_baseline
from src.preprocessing import build_feature_matrix
from src.utils import load_config, load_model


def parse_args():
    """Lit les arguments de la ligne de commande.

    Returns:
        argparse.Namespace: arguments analysés, dont le chemin de configuration
            et le nombre d'exemples à prédire.
    """
    parser = argparse.ArgumentParser(description="Inférence de l'AQI J+1.")
    parser.add_argument("--config", default="configs/config.yaml",
                        help="Chemin du fichier de configuration.")
    parser.add_argument("--n", type=int, default=5,
                        help="Nombre d'exemples les plus récents à prédire.")
    return parser.parse_args()


def main():
    """Charge le modèle enregistré et affiche ses prévisions.

    Reconstruit les variables explicatives de la ville étudiée, sélectionne les
    exemples les plus récents et affiche pour chacun l'AQI du jour courant, la
    prévision du modèle, celle du baseline de persistance et la valeur réelle.
    """
    args = parse_args()
    config = load_config(args.config)
    data_cfg = config["data"]
    target_col = data_cfg["target_column"]

    model = load_model(config["training"]["model_output_path"])

    df = get_city_series(data_cfg["raw_path"], data_cfg["city"],
                         data_cfg["date_column"], data_cfg["city_column"])
    X, y, _ = build_feature_matrix(df, config)

    # Les jours les plus récents font partie du jeu de test : le modèle
    # ne les a jamais vus pendant l'entraînement.
    X_new = X.tail(args.n)
    y_new = y.tail(args.n)

    model_pred = model.predict(X_new)
    baseline_pred = persistence_baseline(X_new, target_col)

    print(f"Prévision de l'AQI du lendemain, {data_cfg['city']}, {args.n} derniers jours\n")
    print(f"{'AQI du jour':>12} {'Modèle':>10} {'Persistance':>12} {'Réel J+1':>10}")
    for today, pred, base, real in zip(X_new[target_col], model_pred, baseline_pred, y_new):
        print(f"{today:>12.0f} {pred:>10.0f} {base:>12.0f} {real:>10.0f}")

    print()
    print_metrics("Modèle", compute_metrics(y_new, model_pred))
    print_metrics("Persistance", compute_metrics(y_new, baseline_pred))


if __name__ == "__main__":
    main()
