"""Point d'entrée de l'entraînement.

Exécute le pipeline complet : chargement des données, preprocessing,
entraînement, évaluation puis enregistrement du modèle.

    python main.py
    python main.py --config configs/config.yaml
"""

import argparse
import copy

import pandas as pd

from src.data import get_city_series
from src.evaluate import compare_with_baseline, compute_metrics, print_metrics
from src.model import persistence_baseline
from src.preprocessing import build_feature_matrix, chronological_split
from src.temporal import fit_temporal_model
from src.train import train_model
from src.utils import load_config, save_model, set_seed


def parse_args():
    """Lit les arguments de la ligne de commande.

    Returns:
        argparse.Namespace: arguments analysés, dont le chemin de configuration.
    """
    parser = argparse.ArgumentParser(description="Entraînement du modèle AQI J+1.")
    parser.add_argument("--config", default="configs/config.yaml",
                        help="Chemin du fichier de configuration.")
    return parser.parse_args()


def main():
    """Enchaîne les étapes du pipeline d'entraînement.

    Charge la configuration, construit le jeu de données de la ville étudiée et
    le découpe par ordre de date. Chaque modèle candidat, y compris les modèles
    de séries temporelles, est entraîné sur le jeu d'entraînement puis comparé sur le jeu de
    validation. Le meilleur est
    évalué une seule fois sur le jeu de test, face au baseline de persistance,
    puis enregistré à l'emplacement indiqué par la configuration.
    """
    args = parse_args()
    config = load_config(args.config)
    set_seed(config["model"]["random_state"])

    data_cfg = config["data"]
    target_col = data_cfg["target_column"]

    # 1. Données
    df = get_city_series(data_cfg["raw_path"], data_cfg["city"],
                         data_cfg["date_column"], data_cfg["city_column"])
    X, y, feature_names = build_feature_matrix(df, config)
    X_train, X_val, X_test, y_train, y_val, y_test = chronological_split(
        X, y, config["split"]["test_size"], config["split"]["val_size"])
    print(f"Ville : {data_cfg['city']} | {len(X)} exemples, {len(feature_names)} variables")
    print(f"Train : {len(X_train)} | Validation : {len(X_val)} | Test : {len(X_test)}\n")

    # 2. Choix du modèle sur le jeu de validation
    print("Comparaison sur le jeu de validation")
    print_metrics("persistance", compute_metrics(y_val, persistence_baseline(X_val, target_col)))

    results = {}
    for model_type in config["model"]["candidates"]:
        # Copie de la config pour ne pas modifier l'originale à chaque tour.
        candidate_cfg = copy.deepcopy(config)
        candidate_cfg["model"]["type"] = model_type
        model, params = train_model(X_train, y_train, candidate_cfg)
        val_metrics = compute_metrics(y_val, model.predict(X_val))
        results[model_type] = (model, params, val_metrics)
        print_metrics(model_type, val_metrics)

    # Modèles de séries temporelles, entraînés sur la même période
    train_end = X_train.index[-1] + pd.Timedelta(days=1)
    for model_type, model_cfg in config["temporal_models"].items():
        model = fit_temporal_model(df, config, model_cfg, train_end)
        val_metrics = compute_metrics(y_val, model.predict(X_val))
        params = {k: v for k, v in model_cfg.items() if k != "method"}
        results[model_type] = (model, params, val_metrics)
        print_metrics(model_type, val_metrics)

    best_type = min(results, key=lambda name: results[name][2]["mae"])
    best_model, best_params, _ = results[best_type]
    print(f"\nMeilleur modèle sur la validation : {best_type} {best_params}\n")

    # 3. Évaluation finale, une seule fois, sur le jeu de test
    print("Évaluation finale sur le jeu de test")
    baseline_test = compute_metrics(y_test, persistence_baseline(X_test, target_col))
    model_test = compute_metrics(y_test, best_model.predict(X_test))
    print_metrics("persistance", baseline_test)
    print_metrics(best_type, model_test)
    gain = compare_with_baseline(model_test, baseline_test)
    print(f"Gain sur la MAE par rapport à la persistance : {gain:+.1f} %\n")

    # 4. Enregistrement
    output_path = config["training"]["model_output_path"]
    save_model(best_model, output_path)
    print(f"Modèle enregistré : {output_path}")


if __name__ == "__main__":
    main()
