
from pydantic import BaseModel, Field, field_validator, ValidationError
from typing import Optional

class ClienteTelcoModel(BaseModel):
    customerID: str = Field(min_length=5, max_length=15)
    gender: str
    SeniorCitizen: int = Field(ge=0, le=1)
    Tenure: int = Field(ge=0) # Meses que lleva en la empresa
    MonthlyCharges: float = Field(gt=0.0)
    TotalCharges: Optional[float] = None

    # ¿Por qué usamos un field_validator? Para interceptar el dato ANTES de la validación estricta de tipo.
    # mode='before' significa: "Corre esta función cuando el dato sea todavía un string/texto del CSV".
    @field_validator('TotalCharges', mode='before')
    @classmethod
    def limpiar_cargos_totales(cls, valor: any) -> Optional[float]:
        # Si el valor es un texto vacío o lleno de espacios en blanco " "
        if isinstance(valor, str) and valor.strip() == "":
            return 0.0 # Imputación segura basada en regla de negocio para clientes nuevos
        
        return valor