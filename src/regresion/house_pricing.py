from datetime import datetime
import pandas as pd
from sklearn.linear_model import Lasso, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score

class EstimadorPreciosCasas:
    def __init__(self, tipo_regularizacion: str = "ridge"):
        self.scaler = StandardScaler()
        # ¿Por qué alpha=1.0? Es el peso de la penalización matemática. 
        # A mayor alpha, más estricto es el control sobre los coeficientes para evitar Overfitting.
        if tipo_regularizacion.lower() == "lasso":
            self.model = Lasso(alpha=1.0, random_state=42)
        else:
            self.model = Ridge(alpha=1.0, random_state=42)
            
    def transformar_caracteristicas(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Aplica Feature Engineering: Transforma el año bruto en antigüedad dinámica
        evitando valores estáticos hardcodeados.
        """
        df_copia = df.copy()
        # Para qué: Obtenemos el año en ejecución real del sistema operativo
        año_actual = datetime.now().year
        
        # Aplicamos tu brillante idea de negocio de forma dinámica
        df_copia["antiguedad"] = año_actual - df_copia["year_built"]
        
        # Eliminamos la columna vieja para limpiar la matriz
        df_copia = df_copia.drop(columns=["year_built"])
        return df_copia

    def entrenar_y_evaluar(self, X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series):
        """Escala las características, entrena el modelo de regresión y calcula métricas continuas"""
        
        # El escalador aprende la distribución de Train y se aplica a ambos para evitar Data Leakage
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Entrenamos el modelo matemático
        self.model.fit(X_train_scaled, y_train)
        
        # Realizamos predicciones continuas (Precios de casas estimadas)
        predicciones = self.model.predict(X_test_scaled)
        
        # Métricas obligatorias para regresión:
        # MAE: En promedio, por cuántos dólares se equivoca el modelo.
        mae = mean_absolute_error(y_test, predicciones)
        # R2 Score: Qué porcentaje de la variación del precio logra explicar nuestro software.
        r2 = r2_score(y_test, predicciones)
        
        return mae, r2, self.model.coef_