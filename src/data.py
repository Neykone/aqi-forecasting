"""Chargement du dataset Air Quality Data in India et sélection d'une ville."""

from pathlib import Path
import pandas as pd


def load_data(path, date_column="Date"):
    """Lit le fichier CSV brut et convertit la colonne de date.

    Args:
        path (str): chemin du fichier CSV, par exemple data/city_day.csv.
        date_column (str): nom de la colonne contenant les dates.

    Returns:
        pandas.DataFrame: données brutes, colonne de date au format datetime.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {file_path}. "
            "Téléchargez city_day.csv depuis Kaggle et placez-le dans data/."
        )

    df = pd.read_csv(file_path)

    if date_column not in df.columns:
        raise ValueError(
            f"Colonne de date '{date_column}' introuvable. "
            f"Colonnes disponibles : {list(df.columns)}"
        )

    df[date_column] = pd.to_datetime(df[date_column])
    return df


def filter_city(df, city, city_column="City"):
    """Ne conserve que les lignes correspondant à une ville.

    Args:
        df (pandas.DataFrame): données de toutes les villes.
        city (str): ville à conserver.
        city_column (str): nom de la colonne des villes.

    Returns:
        pandas.DataFrame: sous-ensemble correspondant à la ville.
    """
    if city_column not in df.columns:
        raise ValueError(
            f"Colonne des villes '{city_column}' introuvable. "
            f"Colonnes disponibles : {list(df.columns)}"
        )

    city_df = df[df[city_column] == city].copy()
    if city_df.empty:
        available = sorted(df[city_column].dropna().unique().tolist())
        raise ValueError(
            f"Aucune donnée trouvée pour la ville '{city}'. "
            f"Villes disponibles : {available}"
        )

    return city_df


def sort_by_date(df, date_column="Date"):
    """Trie les observations par date croissante.

    Args:
        df (pandas.DataFrame): données d'une ville.
        date_column (str): nom de la colonne de date.

    Returns:
        pandas.DataFrame: données triées, index réinitialisé.
    """
    if date_column not in df.columns:
        raise ValueError(
            f"Colonne de date '{date_column}' introuvable. "
            f"Colonnes disponibles : {list(df.columns)}"
        )

    sorted_df = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(sorted_df[date_column]):
        sorted_df[date_column] = pd.to_datetime(sorted_df[date_column])

    sorted_df = sorted_df.sort_values(by=date_column, ascending=True).reset_index(drop=True)
    return sorted_df


def get_city_series(path, city, date_column="Date", city_column="City"):
    """Enchaîne la lecture du fichier, la sélection de la ville et le tri par date.

    Args:
        path (str): chemin du fichier CSV brut.
        city (str): ville à étudier.
        date_column (str): nom de la colonne de date.
        city_column (str): nom de la colonne des villes.

    Returns:
        pandas.DataFrame: série temporelle de la ville, triée par date.
    """
    df = load_data(path, date_column=date_column)
    city_df = filter_city(df, city, city_column=city_column)
    return sort_by_date(city_df, date_column=date_column)