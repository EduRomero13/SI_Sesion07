import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

st.set_page_config(page_title="Ejercicio Student", layout="wide")

st.title("🎓 Ejercicio 2: Procesamiento del Dataset Student Performance")
st.markdown("**Objetivo:** Procesar los datos para un modelo que prediga la nota final (G3) de los estudiantes.")

st.header("1. Carga y Exploración del Dataset")
uploaded_file = st.file_uploader("Carga student-mat.csv", type="csv", key="student_upload")

if uploaded_file is not None:
    try:
        # Intentar detectar si usa ; como separador
        content = uploaded_file.read().decode('utf-8')
        sep = ';' if ';' in content.splitlines()[0] else ','
        uploaded_file.seek(0)
        df = pd.read_csv(uploaded_file, sep=sep)
        st.success(f"✅ Archivo cargado correctamente (sep='{sep}').")
    except Exception as e:
        st.error(f"Error al leer el CSV: {e}")
        st.stop()
else:
    st.info("📁 Por favor, carga el archivo student-mat.csv")
    st.info("💡 **Nota:** Este dataset normalmente usa ';' como separador")
    st.stop()

data_source = "Archivo subido por el usuario"
st.subheader("Exploración inicial")
st.write("**Fuente:** ", data_source)
st.write("Primeras 5 filas (raw):")
st.write(df.head(5))
st.write("Descripción estadística (raw):")
st.write(df.describe(include='all'))
st.write("Valores nulos por columna (raw):")
st.write(df.isnull().sum())

# Analizar variables categóricas: listar y mostrar conteos para las más relevantes
st.subheader("Análisis de variables categóricas")
cat_preview_cols = [c for c in ['school','sex','address','famsize','Pstatus'] if c in df.columns]
cat_cols_all = df.select_dtypes(include=['object', 'category']).columns.tolist()
st.write(f"Columnas categóricas detectadas: {cat_cols_all}")
for c in cat_preview_cols:
    st.write(f"Valores para {c}:")
    st.write(df[c].value_counts(dropna=False))

# 2. Eliminar duplicados e inconsistencias
st.header("2. Limpieza: duplicados e inconsistencias")
dups = df.duplicated().sum()
st.write(f"Duplicados encontrados: {dups}")
if dups > 0:
    df = df.drop_duplicates()
    st.write("Duplicados eliminados.")

# (Valores inconsistentes y conversiones) - convertir columnas esperadas a numéricas y arreglar
st.write("Conversión y limpieza de columnas numéricas esperadas...")
num_expected = ['age', 'absences', 'G1', 'G2', 'G3']
for col in num_expected:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

# Rellenar NaNs en numéricas con la mediana (si existen)
for col in ['age', 'absences', 'G1', 'G2', 'G3']:
    if col in df.columns:
        n_missing = df[col].isnull().sum()
        if n_missing > 0:
            med = df[col].median()
            df[col] = df[col].fillna(med)
            st.write(f"Rellenado {n_missing} nulos en {col} con la mediana: {med}")

# Corregir inconsistencias simples: edades negativas o absurdas, absences negativas
if 'age' in df.columns:
    bad_ages = (df['age'] <= 0).sum()
    if bad_ages > 0:
        med_age = df['age'].median()
        df.loc[df['age'] <= 0, 'age'] = med_age
        st.write(f"Reemplazadas {bad_ages} edades no válidas por la mediana ({med_age}).")
if 'absences' in df.columns:
    bad_abs = (df['absences'] < 0).sum()
    if bad_abs > 0:
        med_abs = df['absences'].median()
        df.loc[df['absences'] < 0, 'absences'] = med_abs
        st.write(f"Reemplazadas {bad_abs} ausencias inválidas por la mediana ({med_abs}).")

# 3. One Hot Encoding para categóricas
st.header("3. Codificación de variables categóricas (One Hot)")
# Aplicar One Hot a las variables categóricas relevantes (ej.: school, sex, address, ...)
possible_cat = ['school','sex','address','famsize','Pstatus','Mjob','Fjob','reason','guardian',
                'schoolsup','famsup','paid','activities','nursery','higher','internet','romantic']
cat_cols = [c for c in possible_cat if c in df.columns]
other_cat = [c for c in df.select_dtypes(include=['object','category']).columns.tolist() if c not in cat_cols]
st.write(f"Columnas categóricas seleccionadas para One Hot: {cat_cols}")
if other_cat:
    st.write(f"Otras columnas categóricas detectadas (también serán codificadas): {other_cat}")

all_cat_to_encode = cat_cols + other_cat
if all_cat_to_encode:
    df_encoded = pd.get_dummies(df, columns=all_cat_to_encode, drop_first=False)
else:
    df_encoded = df.copy()

st.write("Vista previa tras codificación (primeras 5 filas):")
st.write(df_encoded.head(5))

# 4. Normalizar variables numéricas (age, absences, G1, G2)
st.header("4. Normalización de variables numéricas")
num_cols = [c for c in ['age', 'absences', 'G1', 'G2'] if c in df_encoded.columns]
st.write(f"Columnas numéricas a normalizar (si existen): {num_cols}")
scaler = MinMaxScaler()
if num_cols:
    df_encoded[num_cols] = scaler.fit_transform(df_encoded[num_cols])
    st.write("Normalización completada.")
else:
    st.write("No se encontraron las columnas numéricas esperadas para normalizar.")

# 5. Separar X e y
st.header("5. Separar características (X) y objetivo (y)")
if 'G3' not in df_encoded.columns:
    st.error("No se encontró la columna objetivo 'G3'. Asegúrate de que el dataset sea el correcto.")
    st.stop()

y = df_encoded['G3']
X = df_encoded.drop(columns=['G3'])

st.write(f"Dimensiones X: {X.shape}, y: {y.shape}")

# Mostrar primeras filas procesadas
st.subheader("Primeras 5 filas procesadas (features/target)")
st.write(pd.concat([X.head(5), y.head(5)], axis=1))

# 6. División entrenamiento/prueba 80/20
st.header("6. División en entrenamiento (80%) y prueba (20%)")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
st.write(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
st.write(f"y_train: {y_train.shape}, y_test: {y_test.shape}")

# Reto adicional: correlación entre G1,G2,G3
st.header("Reto adicional: Correlación entre G1, G2 y G3")
corr_cols = [c for c in ['G1', 'G2', 'G3'] if c in df.columns]
if len(corr_cols) >= 2:
    corr = df[corr_cols].corr()
    st.write("Correlación (G1,G2,G3) sobre datos limpiados:")
    st.write(corr)
    fig, ax = plt.subplots()
    sns.heatmap(corr, annot=True, cmap='coolwarm', ax=ax)
    st.pyplot(fig)
    # Scatter plot pairwise
    st.write("Distribuciones (G1 vs G2 y G1 vs G3):")
    fig2, axes = plt.subplots(1,2, figsize=(10,4))
    sns.scatterplot(data=df, x='G1', y='G2', ax=axes[0])
    axes[0].set_title('G1 vs G2')
    sns.scatterplot(data=df, x='G1', y='G3', ax=axes[1])
    axes[1].set_title('G1 vs G3')
    st.pyplot(fig2)
else:
    st.write("No hay suficientes columnas G1/G2/G3 para calcular correlación.")

st.success("🎉 ¡Ejercicio Student Performance completado!")
