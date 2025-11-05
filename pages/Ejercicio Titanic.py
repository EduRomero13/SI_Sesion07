import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Ejercicio Titanic", layout="wide")

st.title("🚢 Ejercicio 1: Análisis del Dataset Titanic")
st.markdown("**Objetivo:** Preparar los datos para un modelo que prediga la supervivencia de los pasajeros.")

# 1. Carga del dataset
st.header("1. Carga del Dataset")
uploaded_file = st.file_uploader("Carga tu archivo Titanic.csv", type="csv", key="titanic_upload")

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        st.success("✅ Archivo cargado correctamente.")
    except Exception as e:
        st.error(f"Error al leer el CSV: {e}")
        st.stop()
else:
    try:
        df = sns.load_dataset('titanic')
        st.info("✅ Usando dataset de ejemplo de Seaborn")
    except Exception as e:
        st.error("❌ No se pudo cargar el dataset. Por favor, carga un archivo CSV.")
        st.stop()

# Mostrar información inicial
st.header("2. Exploración inicial")
st.subheader("Info del DataFrame")
buffer = []
buffer.append(df.info())
st.write(df.head(5))
st.write("\nDescripción estadística:")
st.write(df.describe(include='all'))
st.write("\nValores nulos por columna:")
st.write(df.isnull().sum())

# 3. Limpieza de datos
st.header("3. Limpieza de datos")
# Eliminar columnas irrelevantes si existen (Name, Ticket, Cabin)
drop_cols = [c for c in ['Name', 'name', 'Ticket', 'ticket', 'Cabin', 'cabin'] if c in df.columns]
if drop_cols:
    st.write(f"Eliminando columnas irrelevantes: {drop_cols}")
    df = df.drop(columns=drop_cols)

# Eliminar duplicados
dups_before = df.duplicated().sum()
if dups_before > 0:
    st.write(f"Duplicados encontrados: {dups_before} -> eliminando")
    df = df.drop_duplicates()
else:
    st.write("No se encontraron duplicados.")

# Rellenar valores nulos: Age -> media, Embarked -> moda
if 'age' in df.columns or 'Age' in df.columns:
    col_age = 'age' if 'age' in df.columns else 'Age'
    age_mean = df[col_age].mean()
    df[col_age] = df[col_age].fillna(age_mean)
    st.write(f"Rellenado nulos en {col_age} con la media: {age_mean:.2f}")

if 'embarked' in df.columns or 'Embarked' in df.columns:
    col_emb = 'embarked' if 'embarked' in df.columns else 'Embarked'
    mode_emb = df[col_emb].mode().iloc[0]
    # Tratar cadenas vacías como NaN antes de rellenar
    df[col_emb] = df[col_emb].replace('', np.nan)
    mode_emb = df[col_emb].mode().iloc[0]
    df[col_emb] = df[col_emb].fillna(mode_emb)
    st.write(f"Rellenado nulos en {col_emb} con la moda: {mode_emb}")

# Si existe 'fare', rellenar con la media
if 'fare' in df.columns or 'Fare' in df.columns:
    col_fare = 'fare' if 'fare' in df.columns else 'Fare'
    fare_mean = df[col_fare].mean()
    df[col_fare] = df[col_fare].fillna(fare_mean)

st.write("Valores nulos restantes:")
st.write(df.isnull().sum())

# 4. Codificación de variables categóricas (sex, embarked)
st.header("4. Codificación de variables categóricas")
df_encoded = df.copy()
if 'sex' in df_encoded.columns or 'Sex' in df_encoded.columns:
    col_sex = 'sex' if 'sex' in df_encoded.columns else 'Sex'
    df_encoded['sex_encoded'] = df_encoded[col_sex].map({'male': 0, 'female': 1})
    st.write(f"Codificada columna {col_sex} -> sex_encoded")

if 'embarked' in df_encoded.columns or 'Embarked' in df_encoded.columns:
    col_emb = 'embarked' if 'embarked' in df_encoded.columns else 'Embarked'
    df_encoded = pd.get_dummies(df_encoded, columns=[col_emb], prefix=col_emb, dummy_na=False)
    st.write(f"Aplicado one-hot encoding a {col_emb}")

# Asegurar columna objetivo 'survived' o 'survived' en distintos esquemas
target_col = None
for candidate in ['survived', 'Survived', 'survival']:
    if candidate in df_encoded.columns:
        target_col = candidate
        break

if target_col is None:
    st.warning("No se encontró columna objetivo 'survived'. Si existe con otro nombre, renómbrala a 'survived'.")

st.write("Vista previa después de codificación:")
st.write(df_encoded.head(5))

# 5. Estandarización de variables numéricas (Age, Fare)
st.header("5. Estandarización de variables numéricas")
num_cols = []
if 'age' in df_encoded.columns:
    num_cols.append('age')
elif 'Age' in df_encoded.columns:
    num_cols.append('Age')
if 'fare' in df_encoded.columns:
    num_cols.append('fare')
elif 'Fare' in df_encoded.columns:
    num_cols.append('Fare')

scaler = StandardScaler()
if num_cols:
    df_encoded[num_cols] = scaler.fit_transform(df_encoded[num_cols])
    st.write(f"Estandarizadas columnas: {num_cols}")
    # Mostrar los 5 primeros registros procesados (tras estandarización)
    st.subheader("Primeros 5 registros procesados")
    st.write(df_encoded.head(5))
else:
    st.write("No se encontraron columnas numéricas esperadas para estandarizar (Age, Fare)")

# 6. División en entrenamiento y prueba
st.header("6. División entrenamiento/prueba")
if target_col is not None:
    X = df_encoded.drop(columns=[target_col])
    y = df_encoded[target_col]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y if y.nunique() > 1 else None)
    st.write(f"Shape X_train: {X_train.shape}, X_test: {X_test.shape}")
    st.write(f"Shape y_train: {y_train.shape}, y_test: {y_test.shape}")
else:
    st.info("No se puede dividir: falta columna objetivo 'survived'.")

st.success("🎉 ¡Ejercicio Titanic completado!")
