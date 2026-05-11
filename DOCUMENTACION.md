# Proyecto 3 — Motor de Inferencia por Enumeración para Redes Bayesianas

## 1. Objetivo

Diseñar e implementar un programa que:

1. Modele la estructura de una **Red Bayesiana** (DAG) leída desde
   archivos de texto.
2. Cargue las **Tablas de Probabilidad Condicional (CPTs)** de cada
   nodo desde un archivo de texto.
3. Implemente un **Motor de Inferencia por Enumeración** que, dado un
   nodo de consulta y una evidencia, calcule la distribución de
   probabilidad posterior y produzca una **traza** detallada del
   proceso.
4. Sea suficientemente **genérico** como para aplicarse a cualquier
   dominio modelable mediante una Red Bayesiana discreta.

## 2. Diseño orientado a objetos

Se modelaron como clases las entidades representativas:

| Clase            | Archivo                       | Responsabilidad                                             |
|------------------|-------------------------------|-------------------------------------------------------------|
| `Nodo`           | `bayes_net/nodo.py`           | Variable aleatoria discreta + CPT propia.                   |
| `Arco`           | `bayes_net/arco.py`           | Dependencia dirigida `padre -> hijo`.                       |
| `RedBayesiana`   | `bayes_net/red_bayesiana.py`  | DAG, lectura de archivos, visualización, orden topológico.  |
| `MotorInferencia`| `bayes_net/motor_inferencia.py` | Algoritmo de enumeración + traza.                         |

La separación en clases (en lugar de listas o diccionarios sueltos)
permite encapsular el comportamiento, validar invariantes (suma de
probabilidades, padres conocidos, ausencia de ciclos) y facilita
extensiones futuras (p. ej., agregar pesos a los arcos, exportar a
formato gráfico, soportar inferencia aproximada, etc.).

### Diagrama de relaciones

```
RedBayesiana ─── posee ───► {Nodo}            (nodos: dict por nombre)
RedBayesiana ─── posee ───► [Arco]            (arcos: lista)
Nodo         ─── conoce ──► [Nodo padres, Nodo hijos, CPT]
Arco         ─── referencia ► (padre: Nodo, hijo: Nodo)
MotorInferencia ── usa ───► RedBayesiana
```

## 3. Formato de los archivos de entrada

### 3.1 Estructura de la red (`*_estructura.txt`)

Una relación por línea, separada con `->` (también se acepta `,`):

```
# Comentarios con '#'
Robo -> Alarma
Terremoto -> Alarma
Alarma -> JuanLlama
Alarma -> MariaLlama
```

Los nodos se crean automáticamente la primera vez que se mencionan.
Una línea con un único nombre declara un nodo aislado.

### 3.2 Tablas de probabilidad (`*_cpts.txt`)

Cada CPT es un bloque encabezado por `NODO <nombre>`. Opcionalmente
se declara la lista de padres con `PADRES p1, p2, ...`. Cada fila
sigue la sintaxis:

```
<valores_padres> | <valor>=<prob>, <valor>=<prob>, ...
```

Para nodos raíz se omite el lado izquierdo del `|`. Ejemplo:

```
NODO Alarma
PADRES Robo, Terremoto
V, V | V=0.95,  F=0.05
V, F | V=0.94,  F=0.06
F, V | V=0.29,  F=0.71
F, F | V=0.001, F=0.999
```

Este formato es **muy parecido al de las tablas vistas en clase**,
permitiendo modificar las probabilidades editando un simple .txt.

### 3.3 Validaciones automáticas al cargar

- La suma de probabilidades de cada fila debe ser 1.0 (tolerancia
  `1e-6`).
- Cada nodo debe tener todas las combinaciones posibles de valores
  de sus padres definidas en la CPT.
- La red debe ser un DAG (se ejecuta un orden topológico de Kahn que
  detecta ciclos).

## 4. Algoritmo de Inferencia por Enumeración (versión iterativa)

Se implementa una **enumeración iterativa directa**, equivalente al
ENUMERATION-ASK clásico pero sin recursión. Se basa en la
factorización de la red Bayesiana:

    P(x1, ..., xn) = Π_i P(xi | padres(Xi))

y en la fórmula de inferencia:

    P(X | e) = α * Σ_y P(X, e, Y=y)

donde `Y` son las variables ocultas (las que no son ni la consulta
ni la evidencia).

Pseudocódigo:

```
INFERENCIA-POR-ENUMERACIÓN(X, e, red):
   orden  ← orden topológico de la red
   ocultas ← variables que no son X ni están en e
   para cada valor x del dominio de X:
       Q(x) ← 0
       para cada combinación y del producto cartesiano de
              los dominios de las variables ocultas:
           a ← {X=x} ∪ e ∪ {Y=y}                   # asignación completa
           término ← Π_{Xi en orden}  P(a[Xi] | padres(Xi) según a)
           Q(x) ← Q(x) + término
   devolver normalizar(Q)
```

Ventajas de este planteo respecto a la versión recursiva
ENUMERATE-ALL:

- **Cada iteración corresponde exactamente a un término del
  sumatorio**, lo que hace la traza tabular y mucho más fácil de
  auditar a mano.
- **Sin profundidad de recursión** ni indentación creciente: el
  control de flujo es plano.
- **Mismo costo** computacional: O(d^n) en el peor caso, con
  d = tamaño máximo de dominio y n = nº de variables ocultas.

### 4.1 Generación de la traza

`MotorInferencia` acumula en `self.traza`:

- Las variables de consulta, evidencia y ocultas.
- El número total de términos a sumar por cada valor de la consulta.
- Para cada término: la combinación de variables ocultas, el producto
  factorizado completo (`P(Rain=none) * P(Maintenance=yes | Rain=none) * ...`)
  y su valor numérico.
- La suma de los términos por cada valor de la consulta.
- El factor de normalización `α` y la distribución posterior final.

## 5. Ejecución

```bash
# Modo interactivo, ejemplo por defecto (Alarma)
python main.py

# Cargar otra red por línea de comandos
python main.py ejemplos/clima_estructura.txt ejemplos/clima_cpts.txt CespedMojado

# Demo no interactivo con consultas predefinidas y traza completa
python demo.py
```

Menú interactivo de `main.py`:

1. Mostrar estructura de la red.
2. Mostrar las CPTs.
3. Ejecutar inferencia: pide variable de consulta, evidencia
   `Nodo=Valor, Nodo=Valor`, imprime la traza completa y la
   distribución posterior.
4. Cargar otra red.
0. Salir.

## 6. Ejemplos incluidos

### 6.1 Red de Métodos Probabilísticos vista en clase (ejemplo por defecto)

Archivos: `ejemplos/cs50_estructura.txt`, `ejemplos/cs50_cpts.txt`.

Es el ejemplo presentado en clase (basado en CS50 AI – Harvard).
Variables con dominios **no binarios**:

- `Rain ∈ {none, light, heavy}`
- `Maintenance ∈ {yes, no}` (depende de `Rain`)
- `Train ∈ {on_time, delayed}` (depende de `Rain` y `Maintenance`)
- `Appointment ∈ {attend, miss}` (depende de `Train`)

Estructura:

```
Rain ──► Maintenance ──► Train ──► Appointment
   └────────────────────► Train
```

Consultas de muestra (calculadas por el motor):

| Consulta                                     | Resultado            |
|----------------------------------------------|----------------------|
| `P(Appointment)`                             | attend ≈ 0.836, miss ≈ 0.164 |
| `P(Appointment | Rain=heavy)`                | attend ≈ 0.747, miss ≈ 0.253 |
| `P(Rain | Train=delayed)`                    | none ≈ 0.460, light ≈ 0.300, heavy ≈ 0.239 |

### 6.2 Red de la Alarma (Russell & Norvig) — verificación numérica

Archivos: `ejemplos/alarma_estructura.txt`, `ejemplos/alarma_cpts.txt`.

Consulta clásica:

```
P(Robo | JuanLlama=V, MariaLlama=V)
```

Resultado producido por el motor:

```
P(Robo=V | e) = 0.284172
P(Robo=F | e) = 0.715828
```

Que coincide con el valor del libro (≈ 0.284), validando la
implementación.

### 6.2 Red Nublado / Lluvia / Aspersor / Césped Mojado

Archivos: `ejemplos/clima_estructura.txt`, `ejemplos/clima_cpts.txt`.
Demuestra que el motor funciona en **otro dominio** sin modificar
una sola línea de código, simplemente cambiando los archivos de
entrada.

### 6.3 Red ternaria Tiempo → Tráfico

Archivos: `ejemplos/ternario_estructura.txt`,
`ejemplos/ternario_cpts.txt`. Variables con dominios **no binarios**:

- `Tiempo ∈ {Soleado, Nublado, Lluvioso}`
- `Trafico ∈ {Bajo, Medio, Alto}`

Verifica que el motor es realmente genérico para cualquier dominio
discreto, no solo para variables Verdadero/Falso. El dominio se
declara explícitamente con la cláusula `valores=...` en el bloque
`NODO`, y el cargador valida que las filas de la CPT respeten ese
dominio.

## 7. Estructura del proyecto

```
.
├── bayes_net/
│   ├── __init__.py
│   ├── nodo.py
│   ├── arco.py
│   ├── red_bayesiana.py
│   └── motor_inferencia.py
├── ejemplos/
│   ├── alarma_estructura.txt
│   ├── alarma_cpts.txt
│   ├── clima_estructura.txt
│   └── clima_cpts.txt
├── main.py          # CLI interactiva
├── demo.py          # demostración no interactiva
├── DOCUMENTACION.md # este documento
└── README.md
```

## 8. Decisiones de diseño

- **Listas ordenadas para padres**: el orden de los padres es
  significativo en la CPT, por eso `Nodo.padres` es una lista y no
  un conjunto.
- **Doble representación de la estructura**: cada nodo conoce a sus
  padres e hijos, y la red mantiene además una lista explícita de
  `Arco`. Facilita tanto el recorrido (descendiente / ascendente)
  como la enumeración de aristas.
- **Orden topológico determinista**: el algoritmo de Kahn ordena los
  nodos de igual grado de entrada por nombre, garantizando trazas
  reproducibles.
- **Normalización al final**: se calculan `Q(xi)` sin normalizar y se
  divide por su suma, evitando manipular `α` durante la recursión.
- **Sin librerías externas**: todo el motor está implementado en
  Python puro de la biblioteca estándar.

## 9. Verificación

- Resultado numérico del ejemplo de la Alarma idéntico al del libro
  de referencia.
- Validación automática de CPTs al cargar (suma = 1, completitud).
- Detección de ciclos al cargar la estructura.
- Mensajes claros ante errores de formato en los archivos.
