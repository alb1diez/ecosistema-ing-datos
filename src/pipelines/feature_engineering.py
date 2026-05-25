import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

class PipelinePreprocesamiento:
    def __init__(self):
        # Para qué: Inicializamos el codificador profesional. 
        # sparse_output=False nos devuelve una matriz normal de toda la vida en lugar de una matriz comprimida.
        self.encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        
    def separar_datos(self, df: pd.DataFrame, target_col: str):
        """Separa el dataset en variables independientes (X) y la variable objetivo (y)"""
        X = df.drop(columns=[target_col, 'customerID'], errors='ignore')
        y = df[target_col].map({'Yes': 1, 'No': 0}) # Transformamos el Churn textual a binario (1 y 0)
        
        # Aplicamos la separación estricta para Evitar Data Leakage
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        return X_train, X_test, y_train, y_test