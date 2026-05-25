from pydantic import BaseModel, Field, ValidationError

# ¿Por qué creamos un modelo? Para obligar a los datos a tener una estructura fija ANTES de procesarlos.
class ClienteModel(BaseModel):
    nombre: str
    edad: int = Field(gt=0, lt=120) # Validamos que la edad sea un número entero mayor a 0 y menor a 120 años.

def calcular_promedio_edad_pro(clientes_raw: list[dict]) -> float:
    lista_clientes_validos = []
    
    for dato in clientes_raw:
        try:
            # Para qué: Pydantic analiza el diccionario. Si falta la edad o si la edad es un texto como "treinta", saltará un error.
            cliente_validado = ClienteModel(**dato)
            lista_clientes_validos.append(cliente_validado)
        except ValidationError as e:
            print(f"[LOG ERROR] Datos corruptos detectados en el registro {dato}: {e.json()}")
            continue

    if not lista_clientes_validos:
        return 0.0

    # Como ya son objetos validados, accedemos con la notación de punto (.edad) en vez de corchetes (["edad"])
    total_edad = sum(cliente.edad for cliente in lista_clientes_validos)
    return total_edad / len(lista_clientes_validos)

if __name__ == "__main__":
    # Simulación de datos corruptos de una API defectuosa o CSV roto
    datos_de_entrada = [
        {"nombre": "Ana", "edad": 28},
        {"nombre": "Carlos"},                     # Falta la edad (Tu caso planteado)
        {"nombre": "Eva", "edad": -5},             # Edad imposible/corrupta
        {"nombre": "Luis", "edad": "no_tengo_edad"} # Tipo de dato incorrecto
    ]
    
    promedio = calcular_promedio_edad_pro(datos_de_entrada)
    print(f"\n El promedio real calculado de los clientes válidos es: {promedio}")