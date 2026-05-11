# Motor de Inferencia por Enumeración para Redes Bayesianas

Implementación académica en Python puro (sin dependencias externas) de un motor de
inferencia exacta por enumeración sobre Redes Bayesianas discretas.

---

## Tabla de contenidos

1. [Estructura del proyecto](#1-estructura-del-proyecto)
2. [Base teórica](#2-base-teórica)
3. [Formato del archivo de red](#3-formato-del-archivo-de-red)
4. [Clases y API](#4-clases-y-api)
   - [Nodo](#41-nodo)
   - [RedBayesiana](#42-redbayesiana)
   - [MotorInferencia](#43-motorinferencia)
5. [Uso desde la línea de comandos](#5-uso-desde-la-línea-de-comandos)
6. [Uso programático](#6-uso-programático)
7. [Redes de ejemplo](#7-redes-de-ejemplo)
8. [Decisiones de diseño](#8-decisiones-de-diseño)
9. [Restricciones y limitaciones](#9-restricciones-y-limitaciones)

---

## 1. Estructura del proyecto

```
.
├── nodo.py               # Clase Nodo
├── red_bayesiana.py      # Clase RedBayesiana (carga, validación, visualización)
├── motor_inferencia.py   # Clase MotorInferencia (algoritmo de enumeración)
├── main.py               # Menú interactivo por consola
└── ejemplos/
    ├── clase.txt         # Red del ejemplo del curso (Rain → Train → Appointment)
    ├── alarma.txt        # Red clásica de alarma de Russell & Norvig
    ├── clima.txt         # Red de clima con causa común y convergencia
    └── ternario.txt      # Red con dominios ternarios (3 valores por nodo)
```

Cada red se define en un **único archivo de texto** que contiene tanto la estructura
del grafo como las tablas de probabilidad de todos sus nodos.

---

## 2. Base teórica

Una **Red Bayesiana** es un grafo dirigido acíclico donde cada nodo representa una
variable aleatoria discreta y cada arco codifica una dependencia condicional directa.
La probabilidad conjunta de todas las variables se factoriza como:

```
P(x1, ..., xn) = ∏ᵢ  P(xᵢ | padres(Xᵢ))
```

El **algoritmo de inferencia por enumeración** calcula `P(X | e)` de forma exacta
marginalizando las variables ocultas Y:

```
P(X=x | e) = α · Σ_y  P(X=x, e, Y=y)
```

donde cada término del sumatorio se obtiene como el producto de todos los factores
de la red evaluados en la asignación completa `{X=x} ∪ e ∪ {Y=y}`.

### Pseudocódigo (versión iterativa implementada)

```
INFERENCIA-POR-ENUMERACIÓN(X, e, red):
    orden   ← orden topológico de la red
    ocultas ← nodos que no son X ni están en e
    para cada valor x del dominio de X:
        Q(x) ← 0
        para cada combinación y del producto cartesiano
               de los dominios de las variables ocultas:
            a       ← {X=x} ∪ e ∪ {Y=y}           # asignación completa
            término ← ∏_{Xᵢ en orden}  P(a[Xᵢ] | padres(Xᵢ) según a)
            Q(x)    ← Q(x) + término
    devolver normalizar(Q)
```

Cada iteración del bucle interior corresponde exactamente a un término del sumatorio,
lo que produce un detalle tabular claro y auditable.

**Costo computacional**: O(d^h) con `d` = tamaño máximo de dominio y `h` = número
de variables ocultas. Solo es viable para redes pequeñas o consultas con pocas ocultas.

---

## 3. Formato del archivo de red

### Palabras clave reconocidas

| Palabra clave | Significado |
|---------------|-------------|
| `NODO`        | Abre la definición de un nodo nuevo |
| `PADRES`      | Declara los padres del nodo actual (se omite en nodos raíz) |
| `\|`          | Separa los valores de los padres de la distribución de probabilidad |
| `#`           | Comentario: el resto de la línea se ignora |

### Reglas

- Todo nodo debe declarar sus valores con `valores=v1, v2, ...` en la misma línea
  que `NODO`.
- Los padres deben **aparecer en el archivo antes que sus hijos**.
- Un nodo raíz (sin padres) tiene exactamente una fila con `|` al inicio del lado
  izquierdo vacío.
- Un nodo con padres tiene una fila por cada combinación posible de valores de los
  padres, listados en el mismo orden en que se declararon con `PADRES`.
- La distribución de probabilidad de cada fila debe sumar 1 (tolerancia ±1×10⁻⁶).
- Las líneas en blanco se ignoran.

### Sintaxis

```
# Comentario opcional

NODO NombreNodo valores=val1, val2, val3
| val1=0.5, val2=0.3, val3=0.2

NODO OtroNodo valores=si, no
PADRES NombreNodo
val1 | si=0.8, no=0.2
val2 | si=0.4, no=0.6
val3 | si=0.1, no=0.9
```

### Ejemplo mínimo (dos nodos)

```
NODO Lluvia valores=V, F
| V=0.3, F=0.7

NODO Paraguas valores=V, F
PADRES Lluvia
V | V=0.9, F=0.1
F | V=0.2, F=0.8
```

---

## 4. Clases y API

### 4.1 Nodo

**Archivo**: `nodo.py`

Representa una variable aleatoria discreta dentro de la red.

#### Constructor

```python
Nodo(nombre: str, valores: List[str])
```

#### Atributos

| Atributo  | Tipo                                     | Descripción |
|-----------|------------------------------------------|-------------|
| `nombre`  | `str`                                    | Identificador único en la red |
| `valores` | `List[str]`                              | Estados posibles de la variable, declarados explícitamente |
| `padres`  | `List[Nodo]`                             | Nodos predecesores directos (orden significativo) |
| `hijos`   | `List[Nodo]`                             | Nodos sucesores directos |
| `tabla`   | `Dict[Tuple[str,...], Dict[str, float]]` | Tabla de probabilidad condicional |

La clave de `tabla` es una tupla con los valores de los padres en el mismo orden
que `self.padres`. Para nodos raíz la clave es la tupla vacía `()`.

#### Métodos

```python
nodo.set_probabilidad(valores_padres: Tuple, distribucion: Dict) -> None
```
Asigna una fila de la tabla. Lanza `ValueError` si la distribución no suma 1.

```python
nodo.probabilidad(valor: str, valores_padres: Tuple) -> float
```
Devuelve `P(nodo=valor | padres=valores_padres)`. Lanza `KeyError` si la
combinación no existe en la tabla.

```python
nodo.es_raiz() -> bool
```
`True` si el nodo no tiene padres.

---

### 4.2 RedBayesiana

**Archivo**: `red_bayesiana.py`

Grafo dirigido acíclico que agrupa y coordina los nodos.

#### Constructor

```python
RedBayesiana()
```

`self.nodos` es un diccionario `{nombre: Nodo}` con todos los nodos de la red.

#### Construcción manual

```python
red.crear_nodo(nombre: str, valores: List[str]) -> Nodo
```
Crea y registra un nodo nuevo. Lanza `ValueError` si el nombre ya existe.

```python
red.obtener_nodo(nombre: str) -> Nodo
```
Devuelve un nodo existente. Lanza `KeyError` si no existe.

```python
red.agregar_arco(nombre_padre: str, nombre_hijo: str) -> None
```
Registra la dependencia `padre → hijo`. Ambos nodos deben existir previamente.

#### Carga desde archivo

```python
red.cargar_red(ruta_archivo: str) -> None
```

Carga la red completa desde un único archivo de texto con el formato de la
sección 3. Al terminar verifica:

- que el grafo sea acíclico (computable el orden topológico),
- que todas las combinaciones de valores de los padres estén definidas en cada tabla.

Excepciones: `FileNotFoundError`, `ValueError` (con número de línea problemática).

#### Visualización

```python
red.mostrar_estructura() -> str
```
Devuelve la lista de nodos, arcos y el recorrido topológico en formato texto.

```python
red.mostrar_probabilidades() -> str
```
Devuelve todas las tablas de probabilidad en formato texto tabular.

```python
red.orden_topologico() -> List[Nodo]
```
Devuelve los nodos ordenados de padres a hijos (algoritmo de Kahn, desempate
por nombre para resultados deterministas).

```python
red.contar_arcos() -> int
```
Devuelve el número total de arcos de la red.

---

### 4.3 MotorInferencia

**Archivo**: `motor_inferencia.py`

Motor de inferencia exacta por enumeración iterativa.

#### Constructor

```python
MotorInferencia(red: RedBayesiana, generar_detalle: bool = True)
```

#### Atributos

| Atributo          | Tipo           | Descripción |
|-------------------|----------------|-------------|
| `red`             | `RedBayesiana` | Red sobre la que se realizan las consultas |
| `generar_detalle` | `bool`         | Si es `True`, acumula el detalle paso a paso |
| `detalle`         | `List[str]`    | Líneas del detalle de la última consulta |

#### Consulta

```python
motor.consultar(variable: str, evidencia: Dict[str, str]) -> Dict[str, float]
```

Calcula `P(variable | evidencia)` y devuelve la distribución normalizada
`{valor: probabilidad}`.

| Parámetro   | Tipo             | Descripción |
|-------------|------------------|-------------|
| `variable`  | `str`            | Nombre del nodo de consulta |
| `evidencia` | `Dict[str, str]` | `{nombre_nodo: valor_observado}` |

Excepciones:

| Excepción          | Causa |
|--------------------|-------|
| `KeyError`         | La variable o algún nodo de evidencia no existe en la red |
| `ValueError`       | El valor de evidencia no pertenece al dominio del nodo |
| `ZeroDivisionError`| La probabilidad total es cero (evidencia inconsistente) |

#### Detalle paso a paso

```python
motor.obtener_detalle() -> str
```

Devuelve el detalle completo de la última consulta como texto. Contiene:

- Cabecera: variable de consulta, evidencia y variables ocultas identificadas.
- Número total de términos a sumar por cada valor de la variable de consulta.
- Para cada término: combinación de ocultas, producto factorizado y valor numérico.
- Suma parcial al cerrar cada valor de la variable de consulta.
- Factor de normalización α y distribución posterior final.

---

## 5. Uso desde la línea de comandos

```bash
python main.py [ruta_red.txt]
```

Sin argumento carga `ejemplos/clase.txt` por defecto.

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

La opción **3** pide la variable de consulta y la evidencia en formato
`Nodo=Valor, Nodo=Valor` y muestra el detalle completo seguido de la
distribución posterior.

---

## 6. Uso programático

### Carga desde archivo y consulta

```python
from red_bayesiana import RedBayesiana
from motor_inferencia import MotorInferencia

red = RedBayesiana()
red.cargar_red("ejemplos/alarma.txt")

# Consulta sin detalle
motor = MotorInferencia(red, generar_detalle=False)
dist = motor.consultar("Robo", {"JuanLlama": "V", "MariaLlama": "V"})
for valor, prob in dist.items():
    print(f"P(Robo={valor} | ...) = {prob:.6f}")

# Consulta con detalle paso a paso
motor2 = MotorInferencia(red, generar_detalle=True)
motor2.consultar("Alarma", {"Robo": "V"})
print(motor2.obtener_detalle())
```

### Construcción manual de una red

```python
from red_bayesiana import RedBayesiana
from motor_inferencia import MotorInferencia

red = RedBayesiana()

# Los padres deben crearse antes que sus hijos
lluvia = red.crear_nodo("Lluvia", ["V", "F"])
lluvia.set_probabilidad((), {"V": 0.3, "F": 0.7})

paraguas = red.crear_nodo("Paraguas", ["V", "F"])
red.agregar_arco("Lluvia", "Paraguas")
paraguas.set_probabilidad(("V",), {"V": 0.9, "F": 0.1})
paraguas.set_probabilidad(("F",), {"V": 0.2, "F": 0.8})

motor = MotorInferencia(red, generar_detalle=False)
print(motor.consultar("Paraguas", {"Lluvia": "V"}))
```

---

## 7. Redes de ejemplo

### clase.txt — Red del curso

Modela la probabilidad de asistir a una cita en función de la lluvia y el estado del tren.
Variables con dominios no binarios.

```
Rain (none, light, heavy)
 ├─► Maintenance (yes, no)
 │        └─────────┐
 └───────────────► Train (on_time, delayed)
                        └─► Appointment (attend, miss)
```

| Consulta | Resultado |
|----------|-----------|
| `P(Appointment)` | attend ≈ 0.836, miss ≈ 0.164 |
| `P(Appointment \| Rain=heavy)` | attend ≈ 0.747, miss ≈ 0.253 |
| `P(Rain \| Train=delayed)` | none ≈ 0.460, light ≈ 0.300, heavy ≈ 0.239 |

---

### alarma.txt — Red clásica de alarma (Russell & Norvig)

```
Robo (V,F)    Terremoto (V,F)
       └──────────┬──────────┘
              Alarma (V,F)
             ┌─────┴─────┐
    JuanLlama (V,F)  MariaLlama (V,F)
```

| Consulta | Resultado |
|----------|-----------|
| `P(Robo \| JuanLlama=V, MariaLlama=V)` | V ≈ 0.284, F ≈ 0.716 |

El resultado coincide con el valor del libro de referencia (≈ 0.284), validando
la implementación numéricamente.

---

### clima.txt — Red de clima

Ilustra una causa común (`Nublado`) con dos efectos independientes que convergen
en un cuarto nodo.

```
        Nublado (V,F)
       ┌──────┴──────┐
  Aspersor (V,F)  Lluvia (V,F)
       └──────┬──────┘
         CespedMojado (V,F)
```

| Consulta | Resultado |
|----------|-----------|
| `P(Lluvia \| CespedMojado=V)` | V ≈ 0.708, F ≈ 0.292 |

---

### ternario.txt — Red con dominios ternarios

Verifica que el motor funciona para dominios con más de dos valores.

```
Tiempo (Soleado, Nublado, Lluvioso)
 └─► Trafico (Bajo, Medio, Alto)
```

| Consulta | Resultado |
|----------|-----------|
| `P(Trafico \| Tiempo=Lluvioso)` | Bajo=0.10, Medio=0.30, Alto=0.60 |

---

## 8. Decisiones de diseño

**Archivo único por red**
Estructura y tablas de probabilidad se definen en el mismo archivo. No hay
separación entre archivos de estructura y archivos de probabilidades.

**Valores siempre explícitos**
Cada nodo declara sus valores con `valores=` en la línea `NODO`. No se deducen
los estados posibles a partir de las filas de la tabla.

**Orden obligatorio: padres antes que hijos**
Tanto en los archivos de texto como en la construcción manual, los padres deben
existir antes de que se declare cualquier hijo. Esto simplifica el parser y
hace los archivos auto-documentados.

**`crear_nodo` / `obtener_nodo` en lugar de un método único**
Dos métodos con contratos claros: `crear_nodo` falla si el nombre ya existe,
`obtener_nodo` falla si no existe. Evita creaciones accidentales por error tipográfico.

**Lista ordenada para padres**
El orden de los padres es parte del contrato de la tabla de probabilidad (determina
qué columna corresponde a qué padre). Se usa `List` y no `Set`.

**Enumeración iterativa sin recursión**
El bucle principal del motor recorre el producto cartesiano de los dominios de las
variables ocultas de forma plana. Cada iteración corresponde a un término del
sumatorio, lo que facilita la generación del detalle y elimina la profundidad de
pila variable de la versión recursiva.

**Detalle acumulado en lista de cadenas**
`self.detalle` es una lista de cadenas que se rellena durante la consulta y se
puede recuperar como texto con `obtener_detalle()`. No se imprime directamente
para que el motor sea usable tanto en modo interactivo como programático.

**Normalización al final**
Se acumula `Q(x)` sin normalizar y se divide por la suma al terminar todos los
valores. Esto evita calcular `α` de forma incremental y hace la fórmula
directamente legible en el detalle.

**Orden topológico determinista**
El algoritmo de Kahn desempata nodos de igual grado de entrada por nombre
alfabético, garantizando que el detalle sea reproducible independientemente
del orden de inserción en el diccionario.

---

## 9. Restricciones y limitaciones

| Restricción | Detalle |
|-------------|---------|
| Solo variables discretas | Los dominios deben ser finitos y declarados explícitamente |
| Sin aprendizaje | Las tablas de probabilidad se cargan desde archivo; no se estiman a partir de datos |
| Costo exponencial en ocultas | El motor enumera todas las combinaciones de las variables ocultas; no escala a redes grandes |
| Sin optimizaciones | No implementa eliminación de variables, d-separación ni poda por independencia condicional |
| Tablas completas obligatorias | Todas las combinaciones de valores de los padres deben definirse en cada tabla |
| Padres antes que hijos | Restricción de orden tanto en el archivo como en la construcción manual |
