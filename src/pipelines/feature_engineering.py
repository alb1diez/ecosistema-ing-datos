import pandas as pd
from sklearn.model_selection import train_test_split

class PipelinePreprocesamiento:
    def __init__(self):
        pass
        
    def separar_datos(self, df: pd.DataFrame, target_col: str):
        """Separa el dataset en variables independientes (X) y la variable objetivo (y)"""
        # Eliminamos el ID si existiera, o columnas irrelevantes
        X = df.drop(columns=[target_col, 'customerID'], errors='ignore')
        y = df[target_col] # El precio pasa directo como variable continua
        
        # Separación estricta de Train y Test (20% para pruebas)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        return X_train, X_test, y_train, y_test