# Planetary-Defense-Analytics

# Planetary Defense: Asteroid PHA & Diameter Predictor

**Live App:** [Add your Streamlit Cloud link here]

## Overview
This project predicts whether an asteroid is a **Potentially Hazardous Asteroid (PHA)** and estimates its **diameter (in km)** from physical brightness (`H`, `albedo`) and orbital parameters (`a`, `e`, `i`, `om`, `w`, `ma`).

## Two Prediction Tasks
1. **PHA Classification:** Estimates PHA probability and classifies an asteroid as `Potentially Hazardous (Y)` or `Non-PHA (N)` using a tunable decision threshold.
2. **Diameter Regression:** Estimates asteroid diameter in kilometers (`km`) with non-negative output enforcement.

## Pipeline Design
- **Feature Engineering:** Computes circular angle encodings (`*_sin`, `*_cos`), `log1p` transformations, diameter proxy (`est_diameter_proxy`), and derived orbital quantities (`q`, `ad`, `per`, `per_y`, `n`) matching training features.
- **Models:** Uses saved `scikit-learn` pipelines (`models/best_pha_classifier.pkl` and `models/best_diameter_regressor.pkl`) served via `PD_app.py`.

## Results
- **PHA Classifier:** 

================ 1A. Logistic (No Balance) ================

TRAIN -> Acc: 0.9975 | Prec: 0.3526 | Rec: 0.1621 | F1: 0.2221 | AUC: 0.9930

TEST  -> Acc: 0.9975 | Prec: 0.3352 | Rec: 0.1453 | F1: 0.2027 | AUC: 0.9935


================ 1B. Logistic (class_weight='balanced') ================

TRAIN -> Acc: 0.9897 | Prec: 0.1765 | Rec: 1.0000 | F1: 0.3001 | AUC: 0.9977

TEST  -> Acc: 0.9902 | Prec: 0.1827 | Rec: 1.0000 | F1: 0.3089 | AUC: 0.9976


================ 1.C SMOTE + RandomForestClassifier ================

TRAIN -> Acc: 1.0000 | Prec: 1.0000 | Rec: 1.0000 | F1: 1.0000 | AUC: 1.0000

TEST  -> Acc: 0.9978 | Prec: 0.5014 | Rec: 0.8741 | F1: 0.6372 | AUC: 0.9993


================ 1D. XGBoost ================

TRAIN -> Acc: 0.9992 | Prec: 0.8670 | Rec: 0.7653 | F1: 0.8130 | AUC: 0.9973

TEST  -> Acc: 0.9986 | Prec: 0.7236 | Rec: 0.6150 | F1: 0.6649 | AUC: 0.9880

- **Diameter Regressor:** 

================ 2A. RandomForestRegressor (daimeter) ================

TRAIN -> MAE: 0.1525 | RMSE: 0.6998 | R2: 0.9943

TEST  -> MAE: 0.4219 | RMSE: 2.6377 | R2: 0.9310

================ 2B. XGBRegressor (daimeter) ================

TRAIN -> MAE: 0.4317 | RMSE: 1.3131 | R2: 0.9799

TEST  -> MAE: 0.5659 | RMSE: 4.9347 | R2: 0.7586

================ 2B. Linear Regression (daimeter) ================

TRAIN -> MAE: 2.6193 | RMSE: 6.4199 | R2: 0.5197

TEST  -> MAE: 2.6474 | RMSE: 7.9081 | R2: 0.3801

## How to Reproduce
```bash
git clone https://github.com/ajayarora1996/Planetary-Defense-Analytics
cd Planetary-Defense-Analytics
pip install -r requirements.txt
streamlit run PD_app.py
