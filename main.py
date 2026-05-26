import os
import pandas as pd
from src.regresion.house_pricing import EstimadorPreciosCasas
from src.pipelines.feature_engineering import PipelinePreprocesamiento

def ejecutar_modulo_regresion():
    print("\n=== SISTEMA INDUSTRIAL DE ESTIMACIÓN DE PRECIOS (COLOMBIA - COP) ===")
    
    ruta_csv = "propiedades_colombia.csv"
    
    # Principio de robustez: Validamos que el archivo exista antes de intentar abrirlo
    if not os.path.exists(ruta_csv):
        print(f"[ERROR CRÍTICO] No se encontró el archivo de datos en: {ruta_csv}")
        return
        
    # 1. Ingesta de datos desde disco duro
    datos_crudos = pd.read_csv(ruta_csv)
    print(f"[INGESTA] Archivo CSV cargado con éxito. Total registros: {datos_crudos.shape[0]}")
    
    estimador = EstimadorPreciosCasas(tipo_regularizacion="ridge")
    pipeline = PipelinePreprocesamiento()
    
    # 2. Feature Engineering
    datos_transformados = estimador.transformar_caracteristicas(datos_crudos)
    
    # 3. Preparación de matrices usando nuestro Pipeline de Ingeniería
    # 'precio' es nuestra variable objetivo (Target)
    X_train, X_test, y_train, y_test = pipeline.separar_datos(datos_transformados, target_col="precio")
    print(f"[PIPELINE] División de datos lista. Entrenamiento: {X_train.shape[0]} | Prueba: {X_test.shape[0]}")
    
    # 4. Entrenamiento y Evaluación con matrices reales
    mae, r2, coeficientes = estimador.entrenar_y_evaluar(X_train, y_train, X_test, y_test)
    
    print("\n=== MÉTRICAS DEL MODELO EN PRODUCCIÓN ===")
    print(f"Error Medio Absoluto (MAE): $ {mae:,.2f} COP")
    print(f"Coeficiente de Determinación (R² Score): {r2:.4f} (Ajuste del {r2*100:.1f}%)")
    
    print("\n=== ANÁLISIS DE PESO DE LAS CARACTERÍSTICAS ===")
    for col, coef in zip(X_train.columns, coeficientes):
        print(f"Variable: {col:<18} | Coeficiente: {coef:>15,.2f}")

if __name__ == "__main__":
    ejecutar_modulo_regresion()