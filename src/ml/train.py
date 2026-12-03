import pandas as pd
import joblib
from pathlib import Path
import pandas as pd     # Librería para la manipulacion y analisis de los datos
import numpy as np      # Librería para la generación de vectores y matrices

# Modelamiento
from sklearn.ensemble import RandomForestClassifier   # Librería para correr el RandomForest para clasificación
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, ConfusionMatrixDisplay
# Librería para ejecutar la matriz de confusión
from sklearn.model_selection import RandomizedSearchCV, train_test_split
# Librería para separar en los grupos tratamiento y control y realizar validaciones cruzadas
from scipy.stats import randint                       # Librería para calculos cientificos y matemáticos

# Tree Visualisation
from sklearn.tree import export_graphviz
#from IPython.display import Image
#import graphviz
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
# ===================================
# 1. CARGAR DATASET
# ===================================

bank_data = pd.read_csv('./data/bank_limpio.csv', sep=',')
print(bank_data.head())


X = bank_data.drop('y', axis=1)
y = bank_data['y']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# ===================================
#  PIPELINE DE ML
# ===================================

pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),
    (
        "model",
        RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
    )
])

pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)

y_prob = pipeline.predict_proba(X_test)[:, 1]

print("\n===== METRICAS =====")

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1:", f1_score(y_test, y_pred))
print("ROC AUC:", roc_auc_score(y_test, y_prob))

print("\n===== CLASSIFICATION REPORT =====")

print(classification_report(y_test, y_pred))

print("\n===== CONFUSION MATRIX =====")

print(confusion_matrix(y_test, y_pred))

Path("models").mkdir(exist_ok=True)

joblib.dump(
    pipeline,
    "models/random.joblib"
)

print("\nModelo guardado correctamente")
