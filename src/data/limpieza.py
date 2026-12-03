import pandas as pd
import joblib
from pathlib import Path


# ===================================
# 1. CARGAR DATASET
# ===================================

df = pd.read_csv('./data/data_bank.csv', sep=';')
df.head()

print("Dimensiones:", df.shape)

print(df.info())
# Creación de un dataframe seleccionando columnas específicas, esto último por medio de paréntesis cuadrádos
bank_data = df[['age', 'default', 'cons.price.idx', 'cons.conf.idx', 'y']]
bank_data

# Se modifica la columna default reemplazando los valores, no y unknown a 0, y yes a 1
bank_data['default'] = bank_data['default'].map({'no':0,'yes':1,'unknown':0})

# Se modifica la columna y reemplazando los valores, no a 0 y yes a 1
bank_data['y'] = bank_data['y'].map({'no':0,'yes':1})

bank_data

# Visualización de las modificaciones
bank_data.info()


# Guardar dataset
output_path = Path("./data/bank_limpio.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

bank_data.to_csv(output_path, index=False)

# Mostrar resultados
print("Dataset generado correctamente")
print("Registros:", len(bank_data))
print("\nPrimeros registros:")
print(bank_data.head())

print("\nDistribución de variable:")
print(bank_data["y"].value_counts())

print("\nPorcentaje por clase:")
print(bank_data["y"].value_counts(normalize=True) * 100)