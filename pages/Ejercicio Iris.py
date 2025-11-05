import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Ejercicio Iris", layout="wide")

st.title("🌸 Ejercicio 3: Dataset Iris")
st.markdown("**Objetivo:** Implementar un flujo completo de preprocesamiento y visualizar resultados.")

# 1. Carga desde scikit-learn
st.header("1. Carga del Dataset desde scikit-learn")
iris = load_iris()
# Convertir a DataFrame y limpiar nombres de columnas para mayor legibilidad
clean_names = [c.replace(' (cm)','').replace(' ','_') for c in iris.feature_names]
df = pd.DataFrame(iris.data, columns=clean_names)
df['target'] = iris.target
df['target_name'] = df['target'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
st.write("Primeras 5 filas (raw):")
st.write(df.head(5))
st.write("Descripción estadística (antes de estandarizar):")
st.write(df.describe())

# 3. Estandarización con StandardScaler
st.header("2. Estandarización de características")
# Usar los nombres limpios de columnas que definimos arriba
feature_cols = clean_names
scaler = StandardScaler()
X = df[feature_cols].values
X_scaled = scaler.fit_transform(X)
df_scaled = pd.DataFrame(X_scaled, columns=feature_cols)
df_scaled['target'] = df['target']
df_scaled['target_name'] = df['target_name']
st.write("Descripción estadística del dataset estandarizado:")
st.write(df_scaled[feature_cols].describe())
# Mostrar primeros 5 registros procesados
st.subheader("Primeros 5 registros procesados (estandarizados)")
st.write(df_scaled.head(5))

# 4. División en 70% entrenamiento y 30% prueba
st.header("3. División en entrenamiento (70%) y prueba (30%)")
X_scaled_df = df_scaled[feature_cols]
y = df_scaled['target']
X_train, X_test, y_train, y_test = train_test_split(X_scaled_df, y, test_size=0.30, random_state=42, stratify=y)
st.write(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
st.write(f"y_train: {y_train.shape}, y_test: {y_test.shape}")

# 5. Gráfico de dispersión sepal length vs petal length por clase
st.header("4. Gráfico: Sepal length vs Petal length por clase")
fig, ax = plt.subplots()
# usar nombres limpios para etiquetas (sepal_length vs petal_length)
xlabel = clean_names[0]
ylabel = clean_names[2]
# df_scaled usa los nombres limpios también
sns.scatterplot(data=df_scaled, x=xlabel, y=ylabel, hue='target_name', palette='Set1', ax=ax)
ax.set_title('Sepal length vs Petal length (estandarizado)')
ax.set_xlabel(xlabel)
ax.set_ylabel(ylabel)
ax.legend(title='Clase')
st.pyplot(fig)

st.success("🎉 ¡Ejercicio Iris completado!")
