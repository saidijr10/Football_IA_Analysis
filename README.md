# Football IA Analysis

## Description

Ce projet utilise des techniques d'**intelligence artificielle** pour analyser les performances des joueurs de football et prédire leur **impact sur les matchs**.  
Le projet permet de :  
- Entraîner plusieurs modèles de machine learning : Logistic Regression, Random Forest et Gradient Boosting.  
- Visualiser l'**importance des features** (stats des joueurs) pour chaque modèle.  
- Comparer les modèles et interpréter les résultats facilement.  

Le dataset utilisé contient des informations détaillées sur les joueurs de la Premier League : buts, passes décisives, minutes jouées, clean sheets, etc.  

---

## Installation

### Cloner le dépôt

```bash
git clone https://github.com/saidijr10/Football_IA_Analysis.git
cd Football_IA_Analysis
```

### Créer et activer une virtuelle machine

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

```

### Installer les dépendances

```bash
pip install -r requirements.txt
```

---

## Utilisation:

-- Pour entraîner les modèles et visualiser l’importance des features :

```bash
python src/train_models.py
```

- Chaque modèle s’entraîne et affiche les metrics de classification (precision, recall, f1-score).

- Un plot interactif s’affiche pour chaque modèle montrant l’importance des features.

## Explication des plots

- Barres horizontales = chaque feature (stat de joueur)

- Longueur de la barre = importance relative dans la prédiction

- Plus la barre est longue, plus la stat influence le score du joueur.

## Modéles utilisés

| Modèle                  | Explication |
|--------------------------|------------|
| Logistic Regression      | Modèle linéaire qui prédit l’impact avec des coefficients |
| Random Forest            | Ensemble d’arbres de décision. Importance = somme des réductions d’impureté |
| Gradient Boosting        | Ensemble d’arbres construits séquentiellement pour corriger les erreurs précédentes |
