"""Fonctions utilitaires : configuration, reproductibilité, sauvegarde du modèle."""

import random
from pathlib import Path

import joblib
import numpy as np
import yaml


def load_config(config_path="configs/config.yaml"):
    """Charge le fichier de configuration YAML.

    Args:
        config_path (str): chemin du fichier de configuration.

    Returns:
        dict: contenu complet de la configuration.
    """
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed=42):
    """Fixe les graines aléatoires pour rendre les résultats reproductibles.

    Args:
        seed (int): valeur de la graine.
    """
    random.seed(seed)
    np.random.seed(seed)


def save_model(model, path):
    """Enregistre un modèle entraîné sur le disque.

    Args:
        model: estimateur scikit-learn entraîné.
        path (str): chemin du fichier de sortie, extension .pkl.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path):
    """Charge un modèle enregistré précédemment.

    Args:
        path (str): chemin du fichier .pkl.

    Returns:
        L'estimateur chargé.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Modèle introuvable : {path}. Lancez d'abord python main.py."
        )
    return joblib.load(path)