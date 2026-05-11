# Motor de Inferencia por Enumeración — Redes Bayesianas

Implementación académica en Python puro (sin dependencias externas) de un motor de
inferencia exacta por enumeración sobre Redes Bayesianas discretas.

## Características

- Clases orientadas a objetos: `Nodo`, `RedBayesiana`, `MotorInferencia`.
- Cada red se define en un **único archivo de texto** (estructura y tablas de
  probabilidad juntas).
- Motor iterativo que enumera el producto cartesiano de las variables ocultas.
- Detalle paso a paso: una línea por término del sumatorio.
- Validaciones automáticas al cargar: distribuciones, completitud de tablas y
  ausencia de ciclos.
- Menú interactivo por consola.

## Ejecución rápida

```bash
# Menú interactivo con la red del curso (Rain → Train → Appointment)
python main.py

# Cargar cualquier otra red directamente
python main.py ejemplos/alarma.txt
python main.py ejemplos/clima.txt
python main.py ejemplos/ternario.txt
```

## Redes de ejemplo incluidas

| Archivo              | Descripción |
|----------------------|-------------|
| `ejemplos/clase.txt` | Red del curso: Rain → Maintenance → Train → Appointment |
| `ejemplos/alarma.txt`| Red clásica de Russell & Norvig (Robo, Terremoto, Alarma, vecinos) |
| `ejemplos/clima.txt` | Nublado → Aspersor / Lluvia → CespedMojado |
| `ejemplos/ternario.txt` | Dominios de 3 valores: Tiempo → Trafico |

## Formato del archivo de red

```
# Nodo raíz: valores declarados explícitamente
NODO Lluvia valores=V, F
| V=0.3, F=0.7

# Nodo hijo: padres declarados antes que el nodo actual
NODO Paraguas valores=V, F
PADRES Lluvia
V | V=0.9, F=0.1
F | V=0.2, F=0.8
```

## Uso programático

```python
from red_bayesiana import RedBayesiana
from motor_inferencia import MotorInferencia

red = RedBayesiana()
red.cargar_red("ejemplos/alarma.txt")

motor = MotorInferencia(red, generar_detalle=True)
dist = motor.consultar("Robo", {"JuanLlama": "V", "MariaLlama": "V"})

print(motor.obtener_detalle())   # detalle paso a paso
print(dist)                      # {'V': 0.284172, 'F': 0.715828}
```

Documentación completa: [`DOCUMENTACION.md`](DOCUMENTACION.md)
