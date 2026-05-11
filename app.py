"""
app.py
======
Interfaz web (Flask) para visualizar la Red Bayesiana, sus CPTs y
ejecutar inferencias por enumeración con traza paso a paso.

Diseño:
- Una sola página (index.html) con cuatro secciones:
    1. Diagrama SVG de la red (nodos y arcos calculados por niveles).
    2. Tablas de Probabilidad Condicional (CPTs).
    3. Formulario de consulta: variable + evidencia (un select por nodo).
    4. Resultado: distribución posterior + barra + traza colapsable.
- Permite cargar otra red eligiendo entre los ejemplos disponibles.
"""

from __future__ import annotations
import os
from typing import Dict, List, Tuple

from flask import Flask, render_template, request, jsonify

from bayes_net import RedBayesiana, MotorInferencia
from bayes_net.nodo import Nodo


# ---------------------------------------------------------------------- #
# Inicialización de la aplicación
# ---------------------------------------------------------------------- #
app = Flask(__name__, template_folder="templates", static_folder="static")

# Carpeta donde se buscan los pares de archivos *_estructura.txt / *_cpts.txt.
EJEMPLOS_DIR = os.path.join(os.path.dirname(__file__), "ejemplos")

# Mapa de redes disponibles: id -> (titulo, archivo_estructura, archivo_cpts)
REDES_DISPONIBLES: Dict[str, Tuple[str, str, str]] = {
    "ejemplo": (
        "Métodos Probabilísticos (Rain → Maintenance → Train → Appointment)",
        os.path.join(EJEMPLOS_DIR, "ejemplo_estructura.txt"),
        os.path.join(EJEMPLOS_DIR, "ejemplo_probabilidades.txt"),
    ),
}

DEFAULT_RED = "ejemplo"


# ---------------------------------------------------------------------- #
# Utilidades de carga y serialización
# ---------------------------------------------------------------------- #
def cargar(red_id: str) -> RedBayesiana:
    """Carga una red por su id desde los archivos de ejemplo."""
    if red_id not in REDES_DISPONIBLES:
        red_id = DEFAULT_RED
    titulo, est, cpt = REDES_DISPONIBLES[red_id]
    red = RedBayesiana(nombre=titulo)
    red.cargar_estructura(est)
    red.cargar_cpts(cpt)
    return red


def calcular_layout(red: RedBayesiana) -> Dict[str, Tuple[int, int]]:
    """
    Asigna a cada nodo coordenadas (x, y) para dibujarlo en el SVG.

    Usa el "longest path" desde un nodo raíz para definir el nivel
    (eje y) y distribuye horizontalmente los nodos de un mismo nivel.
    """
    # Nivel de cada nodo: máxima distancia desde una raíz.
    niveles: Dict[str, int] = {}
    for nodo in red.orden_topologico():
        if nodo.es_raiz():
            niveles[nodo.nombre] = 0
        else:
            niveles[nodo.nombre] = 1 + max(niveles[p.nombre] for p in nodo.padres)

    # Agrupar por nivel.
    por_nivel: Dict[int, List[str]] = {}
    for nombre, nivel in niveles.items():
        por_nivel.setdefault(nivel, []).append(nombre)
    for nivel in por_nivel:
        por_nivel[nivel].sort()

    # Coordenadas. Espaciados generosos para que se vea bien.
    ancho_col = 220
    alto_fila = 130
    margen_x = 60
    margen_y = 50

    coords: Dict[str, Tuple[int, int]] = {}
    max_por_nivel = max(len(v) for v in por_nivel.values())
    for nivel, nombres in por_nivel.items():
        n = len(nombres)
        # Centrar horizontalmente.
        offset_x = margen_x + (max_por_nivel - n) * ancho_col // 2
        for i, nombre in enumerate(nombres):
            x = offset_x + i * ancho_col + ancho_col // 2
            y = margen_y + nivel * alto_fila + 30
            coords[nombre] = (x, y)
    return coords


def serializar_red(red: RedBayesiana) -> dict:
    """Convierte la red en un dict JSON-amigable para el frontend."""
    coords = calcular_layout(red)
    nodos_data = []
    for nombre, nodo in red.nodos.items():
        x, y = coords[nombre]
        nodos_data.append({
            "nombre": nombre,
            "valores": nodo.valores,
            "padres": [p.nombre for p in nodo.padres],
            "x": x,
            "y": y,
            "es_raiz": nodo.es_raiz(),
        })
    arcos_data = [
        {"padre": a.padre.nombre, "hijo": a.hijo.nombre} for a in red.arcos
    ]

    # CPTs serializadas para tablas HTML.
    cpts_data = []
    for nodo in red.orden_topologico():
        filas = []
        for combo in red._combinaciones_padres(nodo):
            filas.append({
                "padres": list(combo),
                "probs": {v: nodo.cpt[combo][v] for v in nodo.valores},
            })
        cpts_data.append({
            "nombre": nodo.nombre,
            "padres": [p.nombre for p in nodo.padres],
            "valores": nodo.valores,
            "filas": filas,
        })

    # Tamaño del lienzo: derivado de los layouts.
    if coords:
        ancho = max(x for x, _ in coords.values()) + 100
        alto = max(y for _, y in coords.values()) + 80
    else:
        ancho, alto = 600, 400

    return {
        "nombre": red.nombre,
        "nodos": nodos_data,
        "arcos": arcos_data,
        "cpts": cpts_data,
        "ancho_svg": ancho,
        "alto_svg": alto,
    }


# ---------------------------------------------------------------------- #
# Conversión de la traza a estructura para el frontend
# ---------------------------------------------------------------------- #
def parsear_traza(lineas: List[str]) -> List[dict]:
    """
    Convierte cada línea de la traza en un dict con su nivel de
    indentación, para que el frontend la pueda renderizar con estilos.
    """
    eventos = []
    for ln in lineas:
        # Cuántos grupos de 3 espacios hay al inicio (la traza usa "   ").
        sin_indentar = ln.lstrip(" ")
        indent = (len(ln) - len(sin_indentar)) // 3
        eventos.append({"indent": indent, "texto": sin_indentar})
    return eventos


# ---------------------------------------------------------------------- #
# Rutas
# ---------------------------------------------------------------------- #
@app.route("/")
def index():
    """Página principal."""
    return render_template(
        "index.html",
        redes=[(k, v[0]) for k, v in REDES_DISPONIBLES.items()],
        red_id_default=DEFAULT_RED,
    )


@app.route("/api/red/<red_id>")
def api_red(red_id: str):
    """Devuelve la red serializada (estructura + CPTs + layout)."""
    try:
        red = cargar(red_id)
    except (FileNotFoundError, ValueError) as e:
        return jsonify({"error": str(e)}), 400
    return jsonify(serializar_red(red))


@app.route("/api/consulta", methods=["POST"])
def api_consulta():
    """Ejecuta una consulta de inferencia y devuelve traza + resultado."""
    datos = request.get_json(force=True) or {}
    red_id = datos.get("red_id", DEFAULT_RED)
    variable = datos.get("variable", "")
    evidencia = datos.get("evidencia", {}) or {}

    # Eliminar evidencia con valor vacío (significa "sin asignar").
    evidencia = {k: v for k, v in evidencia.items() if v}

    try:
        red = cargar(red_id)
        motor = MotorInferencia(red, generar_traza=True)
        distribucion = motor.consultar(variable, evidencia)
    except (KeyError, ValueError, ZeroDivisionError, FileNotFoundError) as e:
        return jsonify({"error": str(e)}), 400

    return jsonify({
        "variable": variable,
        "evidencia": evidencia,
        "distribucion": distribucion,
        "traza": parsear_traza(motor.traza),
    })


# ---------------------------------------------------------------------- #
# Entrada
# ---------------------------------------------------------------------- #
if __name__ == "__main__":
    # En Replit el preview se sirve por el puerto 5000 con host 0.0.0.0.
    app.run(host="0.0.0.0", port=5000, debug=False)
