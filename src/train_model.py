import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from load_data import load_dataset

def plot_feature_importance(model, feature_names, model_name):
    if hasattr(model, "feature_importances_"): 
        importances = model.feature_importances_
        title = f"Importance des features - {model_name}"
    elif hasattr(model, "coef_"):  
        importances = np.abs(model.coef_[0]) 
        title = f"Coefficients des features - {model_name}"
    else:
        print(f"{model_name} n'a pas d'importance de features disponible.")
        return

    plt.figure(figsize=(10, 6))
    plt.barh(feature_names, importances)
    plt.xlabel("Importance")
    plt.title(title)
    plt.tight_layout()
    plt.ion() 
    plt.show(block=False)
    plt.pause(1)  # pause 1 seconde pour forcer l’affichage
 

def train_models():
    X, y, feature_names = load_dataset("data/fpl.csv")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=120, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=120, random_state=42)
    }

    for name, model in models.items():
        print(f"\n=== {name} ===")
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        print(classification_report(y_test, preds))

       
        plot_feature_importance(model, feature_names, name)

if __name__ == "__main__":
    train_models()
    input("Appuyez sur Entrée pour quitter…")
