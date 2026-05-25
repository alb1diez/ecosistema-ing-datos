from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score

class EntrenadorModelo:
    def __init__(self):
        # ¿Por qué definimos estos hiperparámetros? 
        # n_estimators=100 significa que creará 100 árboles secuenciales.
        # eval_metric='logloss' previene advertencias de deprecación en versiones modernas de XGBoost.
        self.model = XGBClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=42,
            eval_metric='logloss'
        )
        
    def entrenar(self, X_train, y_train):
        """Entrena el algoritmo XGBoost con los datos de entrenamiento preparados"""
        self.model.fit(X_train, y_train)
        print("[INFO] Modelo XGBoost entrenado exitosamente.")
        
    def evaluar(self, X_test, y_test):
        """Evalúa el rendimiento del modelo usando métricas robustas para datos desbalanceados"""
        predicciones = self.model.predict(X_test)
        probabilidades = self.model.predict_proba(X_test)[:, 1] # Probabilidad de que sea 1 (Churn)
        
        # Clasification report nos da Precision, Recall y F1-Score en una sola tabla limpia
        reporte = classification_report(y_test, predicciones)
        auc = roc_auc_score(y_test, probabilidades)
        
        return reporte, auc