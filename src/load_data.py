import pandas as pd

def load_dataset(path: str):
    df = pd.read_csv(path, encoding='latin1')  


    # Sélection des features utiles
    features = [
        "assists",
        "bps",
        "creativity",
        "influence",
        "threat",
        "minutes",
        "clean_sheets",
        "goals_scored",
        "goals_conceded",
        "was_home",
        "position"
    ]

    df = df[features + ["total_points"]].dropna()

    # Variable cible : impact élevé
    df["high_impact"] = (df["total_points"] >= 5).astype(int)

    X = df[features]
    y = df["high_impact"]

    # Encodage de la position
    X = pd.get_dummies(X, columns=["position"], drop_first=True)

    return X, y, X.columns.tolist()
