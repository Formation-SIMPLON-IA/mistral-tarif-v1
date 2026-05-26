# mistral-tarif-v1 — Baseline historique Mistral Assurances

> Modèle de tarification mobilité douce (vélos en libre service),
> déployé en production chez Mistral Assurances depuis 2024.
> Référence à challenger pour le brief **M4-B1** : peut-on faire mieux ?

## Contexte

En 2024, Mistral Assurances a mis en place ce modèle pour estimer la
demande locative horaire (et calibrer les primes saisonnières). Le modèle
tourne en production depuis. **Inès Tabet**, responsable actuariat, doute
qu'il capte bien la saisonnalité — le pic printemps-été est sous-estimé
depuis l'an dernier.

Aujourd'hui (M4-B1) : on dispose du dataset historique (`bike_sharing.csv`)
et on veut savoir s'il faut **garder** ce modèle, **l'améliorer** ou
**le remplacer** par un autre — avec une justification chiffrée.

## Métriques rapportées (test split 20%)

| Métrique | Valeur |
|---|---|
| **R²** | **0.39** | À l'époque rapporté sans contexte (Inès trouve ça bas) |
| MAE | 104.98 | Soit ~105 locations d'erreur moyenne |
| RMSE | 139.44 | Pénalise les grosses erreurs (week-ends, festivals…) |

## Démarche datée 2024 — angles morts assumés

Le code 2024 (`src/train_v1.py`) contient des choix qu'on **ne ferait plus**
aujourd'hui :

1. **Pas de validation croisée** — split simple `train_test_split`. Une
   seule estimation des métriques, fragile statistiquement.
2. **`season` encodé en ordinal 1-4** (`winter=1, spring=2, summer=3,
   fall=4`) — distance arbitraire entre saisons. **OneHotEncoder** ou
   encodage cyclique serait mieux.
3. **Pas d'encodage cyclique** des features `hour` et `month` — modèle
   linéaire incapable de capter la saisonnalité circulaire (heure 23
   est traitée comme « éloignée » de l'heure 0).
4. **LinearRegression sans régularisation** — sensible au bruit, ne capte
   pas les interactions non-linéaires (température × saison, weekend ×
   heure).
5. **Métrique unique** : R² seul rapporté. Pas de MAE ni RMSE → pas de
   sensibilité aux grosses erreurs.

Ces angles morts sont **l'objet du brief M4-B1** : les détecter, les
documenter, **benchmarker 3+ familles de modèles**, **proposer un v2**
qui les corrige (ou justifier de ne pas le faire).

## Schéma du dataset

15 features + cible `total_rentals`. Cf.
[`README.md`](../correctifs-prive/datasets/mistral_bike_sharing/README.md)
pour le détail des colonnes.

⚠️ Piège pédagogique : les colonnes `casual_riders` et `registered_riders`
sont des **composantes de la cible** (`total_rentals = casual + registered`).
**Ne JAMAIS** les utiliser comme features. Ce baseline les exclut — les
apprenants doivent vérifier qu'ils font de même.

## Reproduire le baseline

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Bike Sharing déjà dans data/ (committé)
# 2. (Ré)entraîner la baseline
python src/train_v1.py
# → produit models/mistral_tarif_v1.joblib + .json
```

## Charger le baseline depuis ton repo M4-B1

```python
import joblib

model = joblib.load("path/to/mistral_tarif_v1.joblib")
# C'est une LinearRegression sklearn — interface standard predict()
y_pred = model.predict(X_test)
```

Tu peux scorer **ton propre split** avec ce modèle pour comparer **toutes
choses égales par ailleurs** vs ton nouveau modèle (règle d'or
*comparabilité*).

## Métadonnées complètes

Voir [`models/mistral_tarif_v1.json`](models/mistral_tarif_v1.json).

## Pour le brief M4-B1

- Ce repo est **en lecture seule** côté apprenant.
- Tu **ne modifies pas** ce code 2024 — c'est une référence figée.
- Tu peux **charger** le `.joblib`, le **scorer** sur ton split
  d'évaluation, et **comparer** aux familles que tu testes
  (RandomForest, HistGradientBoosting, etc.).
- Ton **verdict** (`verdict.md`, 5 lignes max) doit dire : on garde, on
  améliore, ou on remplace — avec une raison **chiffrée**.
