from src.ingestion.data_loader import ClienteTelcoModel, ValidationError

def ejecutar_pipeline():
    print("--- INICIANDO ECO-SISTEMA DE INGENIERÍA DE DATOS ---\n")
    
    # Simulación de filas extraídas directamente del archivo de Kaggle (Telco Churn)
    registros_csv_simulados = [
        {
            "customerID": "7590-VHVEG",
            "gender": "Female",
            "SeniorCitizen": 0,
            "Tenure": 1,
            "MonthlyCharges": 29.85,
            "TotalCharges": 29.85 # Dato perfecto
        },
        {
            "customerID": "0002-ORFBO",
            "gender": "Male",
            "SeniorCitizen": 0,
            "Tenure": 0,          # Cliente nuevo!
            "MonthlyCharges": 65.6,
            "TotalCharges": " "   # <-- El famoso espacio en blanco que rompía los tutoriales
        }
    ]
    
    for i, datos in enumerate(registros_csv_simulados, start=1):
        try:
            cliente = ClienteTelcoModel(**datos)
            print(f"[REGISTRO {i} VÁLIDO] ID: {cliente.customerID} | Cargos Totales Imputados: {cliente.TotalCharges}")
        except ValidationError as e:
            print(f"[REGISTRO {i} RECHAZADO] Error en el contrato: {e.json()}")

if __name__ == "__main__":
    ejecutar_pipeline()