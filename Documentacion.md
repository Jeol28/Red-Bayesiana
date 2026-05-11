# Motor de Inferencia por Enumeración para Redes Bayesianas

Proyecto académico en Python puro (sin dependencias externas). Implementa un motor de inferencia exacta por enumeración sobre Redes Bayesianas, con clases orientadas a objetos, carga desde archivo de texto y detalle paso a paso del proceso de cálculo.

---

## Índice

1. [Estructura del proyecto](#1-estructura-del-proyecto)
2. [Conceptos fundamentales](#2-conceptos-fundamentales)
3. [Módulo `nodo.py`](#3-módulo-nodopy)
4. [Módulo `red_bayesiana.py`](#4-módulo-red_bayesianapy)
5. [Módulo `motor_inferencia.py`](#5-módulo-motor_inferenciapy)
6. [Módulo `main.py`](#6-módulo-mainpy)
7. [Formato del archivo de red](#7-formato-del-archivo-de-red)
8. [Ejemplos incluidos](#8-ejemplos-incluidos)
9. [Uso desde la línea de comandos](#9-uso-desde-la-línea-de-comandos)
10. [Uso programático](#10-uso-programático)
11. [Algoritmo de inferencia](#11-algoritmo-de-inferencia)
12. [Restricciones y validaciones](#12-restricciones-y-validaciones)

---

## 1. Estructura del proyecto

```
proyecto/
├── nodo.py               # Clase Nodo: variable aleatoria discreta
├── red_bayesiana.py      # Clase RedBayesiana: grafo dirigido acíclico
├── motor_inferencia.py   # Clase MotorInferencia: inferencia por enumeración
├── main.py               # Punto de entrada con menú interactivo
└── ejemplos/
    ├── clase.txt         # Red del ejemplo del libro de clase (trenes)
    ├── alarma.txt        # Red de alarma clásica (Russel & Norvig)
    ├── clima.txt         # Red de césped mojado
    └── ternario.txt      # Red con dominios de tres valores
```

---

## 2. Conceptos fundamentales

### Red Bayesiana

Una Red Bayesiana es un grafo dirigido acíclico (DAG) donde:

- Cada **nodo** representa una variable aleatoria discreta.
- Cada **arco** `A → B` indica que `A` es padre de `B` (influencia directa).
- Cada nodo tiene una **tabla de probabilidad condicional (TPC)** que define `P(nodo | padres)`.

### Inferencia por consulta

Dada una variable de consulta `X` y una evidencia `e`, se calcula la distribución posterior:

```
P(X | e) = α · Σ_y  P(X, e, Y=y)
```

donde `Y` son las **variables ocultas** (las que no son `X` ni aparecen en la evidencia), y `α` es la constante de normalización.

### Factorización de la probabilidad conjunta

La red permite factorizar la probabilidad conjunta de todas las variables:

```
P(x₁, ..., xₙ) = Π_i  P(xᵢ | padres(Xᵢ))
```

---

## 3. Módulo `nodo.py`

Define la clase `Nodo`, que representa una variable aleatoria discreta.

### Clase `Nodo`

#### Constructor

```python
Nodo(nombre: str, valores: List[str])
```

| Parámetro | Tipo        | Descripción                              |
|-----------|-------------|------------------------------------------|
| `nombre`  | `str`       | Identificador único del nodo en la red.  |
| `valores` | `List[str]` | Lista de estados posibles de la variable.|

#### Atributos

| Atributo  | Tipo                                          | Descripción                                       |
|-----------|-----------------------------------------------|---------------------------------------------------|
| `nombre`  | `str`                                         | Identificador único del nodo.                     |
| `valores` | `List[str]`                                   | Estados posibles. Siempre declarados con `valores=`.|
| `padres`  | `List[Nodo]`                                  | Nodos predecesores directos (orden de inserción). |
| `hijos`   | `List[Nodo]`                                  | Nodos sucesores directos (orden de inserción).    |
| `tabla`   | `Dict[Tuple[str,...], Dict[str, float]]`      | Tabla de probabilidad condicional.                |

La clave de `tabla` es una tupla con los valores de los padres en el mismo orden que `self.padres`. El valor es un diccionario `{valor_nodo: probabilidad}`.

#### Métodos

```python
agregar_padre(padre: Nodo) -> None
```
Agrega un nodo padre evitando duplicados.

```python
agregar_hijo(hijo: Nodo) -> None
```
Agrega un nodo hijo evitando duplicados.

```python
es_raiz() -> bool
```
Devuelve `True` si el nodo no tiene padres.

```python
set_probabilidad(valores_padres: Tuple[str,...], distribucion: Dict[str, float]) -> None
```
Asigna la distribución `P(nodo | padres=valores_padres)`. Lanza `ValueError` si la distribución no suma 1 (tolerancia 1e-6).

```python
probabilidad(valor: str, valores_padres: Tuple[str,...]) -> float
```
Devuelve `P(self=valor | padres=valores_padres)`. Lanza `KeyError` si la combinación no existe en la tabla.

---

## 4. Módulo `red_bayesiana.py`

Define la clase `RedBayesiana`, que gestiona el grafo completo.

### Clase `RedBayesiana`

#### Constructor

```python
RedBayesiana()
```

Crea una red vacía. El atributo `nodos` es un diccionario `{nombre: Nodo}`.

#### Métodos de construcción

```python
crear_nodo(nombre: str, valores: List[str]) -> Nodo
```
Crea y registra un nodo nuevo. Lanza `ValueError` si el nombre ya fue declarado.

```python
obtener_nodo(nombre: str) -> Nodo
```
Devuelve un nodo existente. Lanza `KeyError` si no existe.

```python
agregar_arco(nombre_padre: str, nombre_hijo: str) -> None
```
Registra la dependencia `padre → hijo`. Ambos nodos deben existir previamente.

```python
contar_arcos() -> int
```
Devuelve la cantidad total de arcos de la red.

#### Carga desde archivo

```python
cargar_red(ruta_archivo: str) -> None
```
Carga la estructura y las tablas de probabilidad desde un único archivo de texto. Al finalizar la carga valida:

- Orden topológico válido (sin ciclos).
- Tabla de probabilidad completa en todos los nodos.

Lanza `FileNotFoundError` si el archivo no existe, y `ValueError` ante cualquier error de formato o inconsistencia.

#### Métodos de consulta y visualización

```python
orden_topologico() -> List[Nodo]
```
Devuelve los nodos ordenados topológicamente (padres antes que hijos). Usa el algoritmo de Kahn con desempate alfabético. Lanza `ValueError` si la red contiene un ciclo.

```python
mostrar_estructura() -> str
```
Devuelve una descripción textual de los nodos, arcos y recorrido topológico.

```python
mostrar_probabilidades() -> str
```
Devuelve una descripción textual de todas las tablas de probabilidad condicional.

---

## 5. Módulo `motor_inferencia.py`

Implementa la inferencia exacta por enumeración iterativa.

### Clase `MotorInferencia`

#### Constructor

```python
MotorInferencia(red: RedBayesiana, generar_detalle: bool = True)
```

| Parámetro         | Tipo           | Descripción                                          |
|-------------------|----------------|------------------------------------------------------|
| `red`             | `RedBayesiana` | Red sobre la que se realizan las consultas.          |
| `generar_detalle` | `bool`         | Si es `True`, acumula el detalle paso a paso.        |

#### Atributos

| Atributo          | Tipo         | Descripción                                              |
|-------------------|--------------|----------------------------------------------------------|
| `red`             | `RedBayesiana` | Red Bayesiana asociada.                                |
| `generar_detalle` | `bool`       | Activa o desactiva la generación de detalle.             |
| `detalle`         | `List[str]`  | Líneas del detalle de la última llamada a `consultar()`. |

#### Métodos

```python
consultar(variable: str, evidencia: Dict[str, str]) -> Dict[str, float]
```
Calcula `P(variable | evidencia)` y devuelve la distribución normalizada como `{valor: probabilidad}`.

Validaciones previas al cálculo:
- `variable` debe existir en la red.
- `variable` no puede estar en `evidencia`.
- Cada nodo de `evidencia` debe existir y el valor observado debe pertenecer a su dominio.

```python
obtener_detalle() -> str
```
Devuelve el detalle completo de la última consulta como texto multilínea. Útil para auditar el cálculo.

---

## 6. Módulo `main.py`

Punto de entrada de la aplicación con un menú interactivo en consola.

### Menú principal

```
=========================================
  Motor de Inferencia por Enumeración
=========================================
 1) Mostrar estructura de la red
 2) Mostrar tablas de probabilidad
 3) Realizar inferencia por enumeración
 4) Cargar otra red desde archivo
 0) Salir
```

La opción **3** solicita la variable de consulta y la evidencia en formato `Nodo=Valor` separada por comas, ejecuta la inferencia y muestra el detalle completo seguido del resultado.

### Funciones públicas

```python
cargar_red(ruta: str) -> RedBayesiana
```
Crea una `RedBayesiana` y la carga desde el archivo indicado.

```python
leer_evidencia(red: RedBayesiana, variable_consulta: str) -> Dict[str, str]
```
Solicita la evidencia por consola y la valida sintácticamente.

```python
realizar_consulta(red: RedBayesiana) -> None
```
Orquesta la entrada de datos, la inferencia y la impresión de resultados.

---

## 7. Formato del archivo de red

Un único archivo de texto define tanto la estructura del grafo como las tablas de probabilidad. Las líneas en blanco y las que comienzan con `#` son ignoradas.

### Reglas generales

1. Los **padres deben declararse antes que sus hijos** en el archivo.
2. Todo nodo debe incluir `valores=` en su línea de declaración.
3. La tabla de probabilidad de cada nodo debe cubrir **todas** las combinaciones de valores de sus padres.

### Bloque NODO

```
NODO <nombre> valores=<v1>, <v2>, ...
```

Declara un nodo con su nombre y los valores posibles de su dominio.

### Línea PADRES

```
PADRES <p1>, <p2>, ...
```

Declara los padres del nodo actual. Debe aparecer dentro del bloque del nodo hijo, después de la línea `NODO` y antes de las filas de probabilidad.

### Filas de tabla de probabilidad

```
<vp1>, <vp2>, ... | <val1>=<prob1>, <val2>=<prob2>, ...
```

- La parte izquierda del `|` indica los valores de los padres en el mismo orden que aparecen en `PADRES`.
- La parte derecha asigna una probabilidad a cada valor del nodo.
- Para nodos raíz (sin padres), la parte izquierda se omite: `| val1=p1, val2=p2`.
- Las probabilidades de cada fila deben sumar 1 (tolerancia 1e-6).

### Ejemplo completo (nodo raíz + nodo con padres)

```
# Nodo raíz
NODO Rain valores=none, light, heavy
| none=0.7, light=0.2, heavy=0.1

# Nodo con un padre
NODO Maintenance valores=yes, no
PADRES Rain
none  | yes=0.4, no=0.6
light | yes=0.2, no=0.8
heavy | yes=0.1, no=0.9
```

---

## 8. Ejemplos incluidos

### `ejemplos/clase.txt` — Red de trenes

Red del ejemplo del libro de clase con cuatro nodos y dominio binario/ternario.

```
NODO Rain valores=none, light, heavy
NODO Maintenance valores=yes, no     PADRES Rain
NODO Train valores=on_time, delayed  PADRES Rain, Maintenance
NODO Appointment valores=attend, miss  PADRES Train
```

Consulta de ejemplo: `P(Appointment | Rain=heavy)`

---

### `ejemplos/alarma.txt` — Red de alarma

Red clásica de Russell & Norvig con cinco nodos binarios (V/F).

```
NODO Robo        valores=V, F
NODO Terremoto   valores=V, F
NODO Alarma      valores=V, F   PADRES Robo, Terremoto
NODO JuanLlama   valores=V, F   PADRES Alarma
NODO MariaLlama  valores=V, F   PADRES Alarma
```

Consulta de ejemplo: `P(Robo | JuanLlama=V, MariaLlama=V)`

---

### `ejemplos/clima.txt` — Red de césped mojado

Red con cuatro nodos binarios y dos nodos con el mismo padre.

```
NODO Nublado       valores=V, F
NODO Lluvia        valores=V, F   PADRES Nublado
NODO Aspersor      valores=V, F   PADRES Nublado
NODO CespedMojado  valores=V, F   PADRES Aspersor, Lluvia
```

Consulta de ejemplo: `P(CespedMojado | Lluvia=V)`

---

### `ejemplos/ternario.txt` — Red con dominios de tres valores

Red con dos nodos de dominio ternario para verificar el motor con más de dos estados.

```
NODO Tiempo   valores=Soleado, Nublado, Lluvioso
NODO Trafico  valores=Bajo, Medio, Alto   PADRES Tiempo
```

Consulta de ejemplo: `P(Trafico | Tiempo=Lluvioso)`

---

## 9. Uso desde la línea de comandos

```bash
# Carga el ejemplo de clase por defecto
python main.py

# Carga una red específica
python main.py ejemplos/alarma.txt
```

Al iniciar, el programa muestra cuántos nodos y arcos tiene la red cargada y abre el menú interactivo.

### Ejemplo de sesión

```
Cargando red desde: ejemplos/clase.txt
[OK] Red cargada con 4 nodos y 4 arcos.

=========================================
  Motor de Inferencia por Enumeración
=========================================
 1) Mostrar estructura de la red
 2) Mostrar tablas de probabilidad
 3) Realizar inferencia por enumeración
 4) Cargar otra red desde archivo
 0) Salir
Opción> 3

Nodos disponibles: Appointment, Maintenance, Rain, Train
Variable de consulta> Appointment

Ingrese la evidencia en formato 'Nodo=Valor' separada por comas.
Evidencia> Rain=heavy

--- DETALLE DE INFERENCIA ---
=== Inferencia por Enumeración (iterativa) ===
Variable de consulta : Appointment  (dominio=['attend', 'miss'])
Evidencia            : {'Rain': 'heavy'}
Variables ocultas    : Maintenance ['yes', 'no'], Train ['on_time', 'delayed']
Términos a sumar por valor de 'Appointment': 4
...

--- RESULTADO ---
P(Appointment | {'Rain': 'heavy'}) =
   Appointment=attend: 0.747000
   Appointment=miss: 0.253000
```

---

## 10. Uso programático

```python
from red_bayesiana import RedBayesiana
from motor_inferencia import MotorInferencia

# Cargar la red
red = RedBayesiana()
red.cargar_red("ejemplos/alarma.txt")

# Inspeccionar la red
print(red.mostrar_estructura())
print(red.mostrar_probabilidades())

# Realizar una consulta sin detalle
motor = MotorInferencia(red, generar_detalle=False)
dist = motor.consultar("Robo", {"JuanLlama": "V", "MariaLlama": "V"})
# dist == {'V': 0.284..., 'F': 0.715...}

# Realizar una consulta con detalle
motor_detalle = MotorInferencia(red, generar_detalle=True)
dist = motor_detalle.consultar("Robo", {"JuanLlama": "V"})
print(motor_detalle.obtener_detalle())
```

### Construir una red en código

```python
from red_bayesiana import RedBayesiana

red = RedBayesiana()

# Los padres siempre antes que los hijos
red.crear_nodo("Clima", ["Sol", "Lluvia"])
red.crear_nodo("Trafico", ["Fluido", "Lento"])

red.agregar_arco("Clima", "Trafico")

red.obtener_nodo("Clima").set_probabilidad((), {"Sol": 0.7, "Lluvia": 0.3})
red.obtener_nodo("Trafico").set_probabilidad(("Sol",),   {"Fluido": 0.9, "Lento": 0.1})
red.obtener_nodo("Trafico").set_probabilidad(("Lluvia",), {"Fluido": 0.3, "Lento": 0.7})
```

---

## 11. Algoritmo de inferencia

El motor implementa la **enumeración iterativa** sobre el producto cartesiano de las variables ocultas.

### Pasos

1. **Identificar variables ocultas**: todos los nodos que no son la variable de consulta ni están en la evidencia.
2. **Para cada valor `x` de la variable de consulta**:
   - Para cada combinación `y` de los dominios de las variables ocultas:
     - Construir la asignación completa: `a = {X=x} ∪ e ∪ {Y=y}`.
     - Calcular el término: `t = Π_i P(a[Xᵢ] | padres(Xᵢ) según a)` (recorrido topológico).
     - Acumular: `Q(x) += t`.
3. **Normalizar**: `α = 1 / Σ_x Q(x)`, devolver `{x: α·Q(x)}`.

### Costo computacional

```
O(n · d^h)
```

donde `n` es el número de nodos, `d` el tamaño máximo de dominio y `h` el número de variables ocultas.

### Detalle paso a paso

Con `generar_detalle=True`, cada término del sumatorio se escribe con:
- El índice del término y los valores asignados a las ocultas.
- El producto de factores `P(nodo=v | padres)` con sus valores numéricos.
- El valor del término.

Al final de cada valor de consulta se muestra `Σ términos`, y al finalizar se muestra la normalización completa.

---

## 12. Restricciones y validaciones

### Al cargar el archivo

| Situación                                         | Error lanzado    |
|---------------------------------------------------|------------------|
| El archivo no existe                              | `FileNotFoundError` |
| `NODO` sin `valores=`                             | `ValueError`     |
| `PADRES` fuera de un bloque `NODO`                | `ValueError`     |
| Padre declarado antes de existir en la red        | `ValueError`     |
| Fila con distinta cantidad de valores que padres  | `ValueError`     |
| Valor de fila no pertenece al dominio del nodo    | `ValueError`     |
| Valor de padre no pertenece al dominio del padre  | `ValueError`     |
| Distribución que no suma 1                        | `ValueError`     |
| Tabla incompleta (falta alguna combinación)       | `ValueError`     |
| Ciclo en el grafo                                 | `ValueError`     |
| Línea no reconocida                               | `ValueError`     |

### Al realizar una consulta

| Situación                                         | Error lanzado    |
|---------------------------------------------------|------------------|
| Variable de consulta no existe en la red          | `KeyError`       |
| Variable de consulta también está en la evidencia | `ValueError`     |
| Nodo de evidencia no existe en la red             | `KeyError`       |
| Valor de evidencia fuera del dominio del nodo     | `ValueError`     |
| Probabilidad total igual a cero                   | `ZeroDivisionError` |
