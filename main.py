import streamlit as st

# Configuración de la página
st.set_page_config(
    page_title="Principal",
    page_icon="🎯",
    layout="wide",
)


def main():
    # Página principal simple y limpia
    st.title("🎯 Procesamiento de datos")

    # Tarjeta de perfil simple y bonita en el principal
    with st.container():
        st.markdown(
            """
<div style='display:flex; align-items:center; gap:20px;'>
  <div style='font-size:64px;'>👨‍🎓</div>
  <div>
    <h3 style='margin:0'>Eduardo Romero Vasquez</h3>
    <p style='margin:0'><strong>Universidad:</strong> Universidad Nacional de Trujillo</p>
    <p style='margin:0'><strong>Ciclo de estudio:</strong> Sexto</p>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )

    st.markdown("---")

    st.markdown(
        "Aplicar las etapas del procesamiento de datos (carga, exploración, limpieza, codificación, "
        "normalización y división de datos) sobre diferentes conjuntos de datos reales usando Python "
        "y bibliotecas como pandas y scikit-learn."
    )

    st.markdown("\n### 📋 Etapas a considerar en cada ejercicio\n")
    st.markdown(
        "1. **Carga del dataset**  \n"
        "2. **Exploración inicial** (info, describe, nulls, tipos de datos)  \n"
        "3. **Limpieza de datos** (valores nulos, duplicados, outliers)  \n"
        "4. **Codificación de variables categóricas**  \n"
        "5. **Normalización o estandarización**  \n"
        "6. **División en conjuntos de entrenamiento y prueba"
    )

    st.markdown("---\n\n## 📚 Ejercicios Disponibles\n")
    st.markdown(
        "- **🚢 Ejercicio 1: Titanic** - Predicción de supervivencia  \n"
        "- **🎓 Ejercicio 2: Student Performance** - Predicción de notas  \n"
        "- **🌸 Ejercicio 3: Iris** - Clasificación de flores"
    )

    # Información adicional en expanders (conservadas)
    with st.expander("📦 Dependencias y Librerías"):
        st.code(
            """
streamlit
pandas
numpy
scikit-learn
matplotlib
seaborn
"""
        )

    with st.expander("🎯 Instrucciones de Uso"):
        st.markdown(
            "1. Selecciona un ejercicio del panel lateral  \n"
            "2. Sigue las instrucciones paso a paso  \n"
            "3. Sube los archivos cuando sea necesario  \n"
            "4. Observa los resultados y transformaciones"
        )


if __name__ == "__main__":
    main()
