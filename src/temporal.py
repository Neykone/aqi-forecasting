"""Modèles de séries temporelles : famille ARIMA et lissage exponentiel.

Ces modèles travaillent sur la série quotidienne de l'AQI plutôt que sur le
tableau de variables construit par le preprocessing. Deux familles sont
disponibles, choisies par la clé method de la configuration :

- sarimax : AR, ARIMA, SARIMA et SARIMAX (avec polluants externes)
- exp_smoothing : lissage exponentiel simple, Holt amorti, Holt-Winters

La classe TemporalForecaster leur donne la même méthode predict que les
modèles de scikit-learn, pour qu'ils soient comparés de la même façon dans
main.py.
"""

import pandas as pd
from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX


def build_daily_series(df, date_column="Date", target_column="AQI"):
    """Construit la série quotidienne de l'AQI, indexée par date.

    Args:
        df (pandas.DataFrame): données d'une ville, triées par date.
        date_column (str): nom de la colonne de date.
        target_column (str): nom de la colonne de l'AQI.

    Returns:
        tuple: (series, daily) où series est l'AQI jour par jour et daily le
            tableau complet indexé par date, avec une ligne par jour.
    """
    daily = df.set_index(date_column).asfreq("D")
    return daily[target_column], daily


def build_exog(daily, columns, max_gap=3):
    """Construit les variables externes de SARIMAX : les polluants de la veille.

    Pour prédire l'AQI du jour J+1, on ne connaît que les mesures du jour J.
    Chaque ligne datée J+1 contient donc les polluants du jour J.

    Args:
        daily (pandas.DataFrame): données indexées par date, une ligne par jour.
        columns (list): polluants utilisés. Liste vide si le modèle n'en utilise pas.
        max_gap (int): nombre maximal de jours consécutifs comblés par interpolation.

    Returns:
        pandas.DataFrame ou None: variables externes, ou None si columns est vide.
    """
    if not columns:
        return None
    exog = daily[columns].interpolate(method="linear", limit=max_gap)
    # SARIMAX refuse les valeurs manquantes : les trous longs reprennent la
    # dernière valeur connue.
    exog = exog.ffill().bfill()
    return exog.shift(1).bfill()


def build_statsmodels_model(series, exog, model_cfg):
    """Crée le modèle statsmodels décrit par la configuration, sans l'entraîner.

    Args:
        series (pandas.Series): AQI quotidien sur la période voulue.
        exog (pandas.DataFrame ou None): variables externes sur la même période.
        model_cfg (dict): réglages du modèle, dont la clé method.

    Returns:
        Un modèle SARIMAX ou ExponentialSmoothing de statsmodels.
    """
    method = model_cfg["method"]
    if method == "sarimax":
        return SARIMAX(series, exog=exog, order=tuple(model_cfg["order"]),
                       seasonal_order=tuple(model_cfg["seasonal_order"]))
    if method == "exp_smoothing":
        return ExponentialSmoothing(series, trend=model_cfg["trend"],
                                    damped_trend=model_cfg["damped_trend"],
                                    seasonal=model_cfg["seasonal"])
    raise ValueError(f"Méthode inconnue : {method}. Choix possibles : sarimax, exp_smoothing")


class TemporalForecaster:
    """Modèle temporel entraîné, utilisable comme un modèle scikit-learn.

    Args:
        results: résultat de l'ajustement statsmodels.
        series (pandas.Series): AQI quotidien complet.
        exog (pandas.DataFrame ou None): variables externes sur toute la période.
    """

    def __init__(self, results, series, exog):
        self.results = results
        self.series = series
        self.exog = exog

    def predict(self, X):
        """Prédit l'AQI du lendemain pour chaque ligne de X.

        Les paramètres appris sur l'entraînement restent fixes. Chaque prévision
        n'utilise que les AQI observés jusqu'au jour de la ligne.

        Args:
            X (pandas.DataFrame): variables explicatives, indexées par la date du jour.

        Returns:
            numpy.ndarray: prévisions de l'AQI du lendemain.
        """
        if self.exog is None:
            full = self.results.apply(self.series)
        else:
            full = self.results.apply(self.series, exog=self.exog)
        pred = full.get_prediction(start=self.series.index[0], dynamic=False).predicted_mean
        next_days = pd.DatetimeIndex(X.index) + pd.Timedelta(days=1)
        return pred.reindex(next_days).to_numpy()


def fit_temporal_model(df, config, model_cfg, train_end):
    """Entraîne un modèle temporel sur la période d'entraînement.

    Args:
        df (pandas.DataFrame): données d'une ville, triées par date.
        config (dict): configuration du projet.
        model_cfg (dict): réglages du modèle, issus de temporal_models dans la config.
        train_end (pandas.Timestamp): dernière date utilisée pour l'entraînement.

    Returns:
        TemporalForecaster: modèle entraîné.
    """
    data_cfg = config["data"]
    series, daily = build_daily_series(df, data_cfg["date_column"], data_cfg["target_column"])
    exog = build_exog(daily, model_cfg.get("exog", []), config["preprocessing"]["max_gap"])
    train_exog = None if exog is None else exog.loc[:train_end]
    model = build_statsmodels_model(series.loc[:train_end], train_exog, model_cfg)
    results = model.fit(disp=False, maxiter=200)
    return TemporalForecaster(results, series, exog)
