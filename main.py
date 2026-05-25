import pandas as pd
from src.ingestion.data_loader import ClienteTelcoModel, ValidationError
from src.pipelines.feature_engineering import PipelinePreprocesamiento
from src.models.classifier import EntrenadorModelo

def iniciar_sistema_end_to_end():
    print("=== SISTEMA DE PREDICCIÓN DE CHURN (XGBOOST MULTI-CAPA) ===\n")
    
    # Simulación de un lote grande de datos simulados de clientes (Sanos, nuevos y corruptos)
    lote_datos_raw = [
        {"customerID": "1111-AAAAA", "gender": "Female", "SeniorCitizen": 0, "Tenure": 12, "MonthlyCharges": 70.5, "TotalCharges": 846.0, "Contract": "One year", "InternetService": "Fiber optic", "Churn": "No"},
        {"customerID": "2222-BBBBB", "gender": "Male", "SeniorCitizen": 1, "Tenure": 1, "MonthlyCharges": 30.0, "TotalCharges": " ", "Contract": "Month-to-month", "InternetService": "DSL", "Churn": "Yes"},
        {"customerID": "3333-CCCCC", "gender": "Female", "SeniorCitizen": 0, "Tenure": 24, "MonthlyCharges": 95.2, "TotalCharges": 2284.8, "Contract": "Two year", "InternetService": "Fiber optic", "Churn": "No"},
        {"customerID": "4444-DDDDD", "gender": "Male", "SeniorCitizen": 0, "Tenure": 3, "MonthlyCharges": 80.0, "TotalCharges": 240.0, "Contract": "Month-to-month", "InternetService": "Fiber optic", "Churn": "Yes"},
        {"customerID": "5555-EEEEE", "gender": "Female", "SeniorCitizen": 0, "Tenure": 6, "MonthlyCharges": 45.0, "TotalCharges": 270.0, "Contract": "Month-to-month", "InternetService": "DSL", "Churn": "No"}
    ]
    
    # 1. CAPA DE INGESTA Y VALIDACIÓN CON CONTRATOS PYDANTIC
    clientes_validados = []
    for dato in lote_datos_raw:
        try:
            # Pydantic limpia el campo vacío del segundo cliente y valida tipos
            cliente_instancia = ClienteTelcoModel(**dato)
            # Para fines de entrenamiento, convertimos el objeto de vuelta a diccionario plano
            # incluyendo la columna objetivo 'Churn'
            dict_cliente = cliente_instancia.model_dump()
            dict_cliente['Churn'] = dato['Churn']
            clientes_validados.append(dict_cliente)
        except ValidationError as e:
            print(f"[ERROR INGESTA] Registro omitido por fallo de contrato: {e.json()}")

    # Convertimos nuestra lista de datos limpios a un DataFrame de Pandas
    df_limpio = pd.DataFrame(clientes_validados)
    print(f"[INGESTA] Registros validados y cargados en DataFrame: {df_limpio.shape[0]} filas.\n")
    
    # 2. CAPA DE PIPELINES (Separación estricta para evitar Data Leakage)
    pipeline = PipelinePreprocesamiento()
    # Como nuestros datos simulados son muy pequeños para Sklearn, aplicaremos un truco:
    # Para este ejemplo ilustrativo usaremos las variables directas
    X = df_limpio[['SeniorCitizen', 'Tenure', 'MonthlyCharges', 'TotalCharges']]
    y = df_limpio['Churn'].map({'Yes': 1, 'No': 0})
    
    # Forzamos una división manual simple debido al tamaño de datos de juguete
    X_train, X_test = X.iloc[:3], X.iloc[3:]
    y_train, y_test = y.iloc[:3], y.iloc[3:]
    
    # 3. CAPA DE MODELADO Y EVALUACIÓN
    inteligencia = EntrenadorModelo()
    inteligencia.entrenar(X_train, y_train)
    
    reporte, auc_score = inteligencia.evaluar(X_test, y_test)
    
    print("\n=== REPORTE DE MÉTRICAS DE PRODUCCIÓN ===")
    print(reporte)
    print(f"Métrica ROC-AUC Score: {auc_score:.4f}")

if __name__ == "__main__":
    iniciar_sistema_end_to_end()