import streamlit as st

# Configuración de la página
st.set_page_config(
    page_title="Principal",
    page_icon="🎯",
    layout="wide"
)

def main():
    # Mostrar título del menú en la barra lateral
    st.title("🎯 Procesamiento de datos")
    
    st.markdown("""
    ## Objetivo General
    
    Aplicar las etapas del procesamiento de datos (carga, exploración, limpieza, codificación, 
    normalización y división de datos) sobre diferentes conjuntos de datos reales usando Python 
    y bibliotecas como pandas y scikit-learn.
    
    ---
    
    ### 📋 Etapas a considerar en cada ejercicio
    
    1. **Carga del dataset**  
    2. **Exploración inicial** (info, describe, nulls, tipos de datos)  
    3. **Limpieza de datos** (valores nulos, duplicados, outliers)  
    4. **Codificación de variables categóricas**  
    5. **Normalización o estandarización**  
    6. **División en conjuntos de entrenamiento y prueba**
    
    ---
    
    ## 📚 Ejercicios Disponibles
    
    Navega a través de los ejercicios usando el panel lateral:
    
    - **🚢 Ejercicio 1: Titanic** - Predicción de supervivencia
    - **🎓 Ejercicio 2: Student Performance** - Predicción de notas
    - **🌸 Ejercicio 3: Iris** - Clasificación de flores
    
    """)
    
    # Información adicional
    with st.expander("📦 Dependencias y Librerías"):
        st.code("""
        streamlit
        pandas
        numpy
        scikit-learn
        matplotlib
        seaborn
        """)
    
    with st.expander("🎯 Instrucciones de Uso"):
        st.markdown("""
        1. Selecciona un ejercicio del panel lateral
        2. Sigue las instrucciones paso a paso
        3. Sube los archivos cuando sea necesario
        4. Observa los resultados y transformaciones
        """)

if __name__ == "__main__":
    main()
