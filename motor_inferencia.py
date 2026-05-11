"""
Módulo motor_inferencia
=======================
Implementa el algoritmo de Inferencia por Enumeración para Redes
Bayesianas usando una enumeración iterativa directa sobre el
producto cartesiano de las variables ocultas.

Idea
----
Dada una variable de consulta X, una evidencia e y la red Bayesiana,
queremos calcular:

    P(X=x | e) = α * Σ_y  P(X=x, e, Y=y)

donde Y son las variables ocultas y la probabilidad conjunta se
factoriza usando la red:

    P(x1,...,xn) = Π_i  P(xi | padres(Xi))

Algoritmo (forma iterativa):

    para cada valor x de X:
        Q(x) <- 0
        para cada combinación y de las variables ocultas:
            asignación a <- {X=x} ∪ e ∪ {Y=y}
            término       <- Π_i  P(a[Xi] | padres(Xi) según a)
            Q(x)          <- Q(x) + término
    devolver normalizar(Q)

Este enfoque:
- es plano y fácil de auditar (cada iteración corresponde a un
  término del sumatorio),
- produce un detalle tabular claro: una fila por término del
  sumatorio,
- evita la indentación creciente y la recursión.

El costo computacional es O(d^n) en el peor caso, con
d = tamaño máximo de dominio y n = nº de variables ocultas.
"""

from __future__ import annotations
from itertools import product
from typing import Dict, List, Tuple

from nodo import Nodo
from red_bayesiana import RedBayesiana


class MotorInferencia:
    """Motor de inferencia exacta por enumeración (versión iterativa)."""

    def __init__(self, red: RedBayesiana, generar_detalle: bool = True):
        """Red Bayesiana sobre la que se realizan las consultas."""
        self.red: RedBayesiana = red

        """Si es True, se acumulan líneas de detalle para mostrar el proceso."""
        self.generar_detalle: bool = generar_detalle

        """Líneas del detalle generado en la última llamada a consultar()."""
        self.detalle: List[str] = []

    # ------------------------------------------------------------------ #
    # API principal
    # ------------------------------------------------------------------ #
    def consultar(
        self, variable: str, evidencia: Dict[str, str]
    ) -> Dict[str, float]:
        """
        Calcula P(variable | evidencia) y devuelve la distribución
        normalizada como un diccionario {valor: probabilidad}.

        Parámetros:
            variable:   nombre del nodo de consulta.
            evidencia:  diccionario {nombre_nodo: valor_observado}.
        """
        # ---------------- Validaciones básicas ----------------
        if variable not in self.red.nodos:
            raise KeyError(f"La variable de consulta '{variable}' no existe en la red.")
        if variable in evidencia:
            raise ValueError(
                f"La variable de consulta '{variable}' no puede aparecer "
                "también como evidencia."
            )
        for ev, val in evidencia.items():
            if ev not in self.red.nodos:
                raise KeyError(f"La variable de evidencia '{ev}' no existe en la red.")
            if val not in self.red.nodos[ev].valores:
                raise ValueError(
                    f"El valor '{val}' no pertenece al dominio "
                    f"{self.red.nodos[ev].valores} del nodo '{ev}'."
                )

        nodo_consulta = self.red.nodos[variable]
        orden = self.red.orden_topologico()  # garantiza padres antes que hijos

        # Identificar variables ocultas: ni la consulta ni la evidencia.
        ocultas: List[Nodo] = [
            n for n in orden if n.nombre != variable and n.nombre not in evidencia
        ]

        # ---------------- Encabezado de detalle ----------------
        self.detalle = []
        self._escribir("=== Inferencia por Enumeración (iterativa) ===")
        self._escribir(f"Variable de consulta : {variable}  (dominio={nodo_consulta.valores})")
        self._escribir(f"Evidencia            : {evidencia if evidencia else '(ninguna)'}")
        if ocultas:
            self._escribir(
                "Variables ocultas    : "
                + ", ".join(f"{n.nombre} {n.valores}" for n in ocultas)
            )
            num_terminos = 1
            for n in ocultas:
                num_terminos *= len(n.valores)
            self._escribir(
                f"Términos a sumar por valor de '{variable}': {num_terminos} "
                f"(producto de tamaños de dominio de las ocultas)"
            )
        else:
            self._escribir("Variables ocultas    : (ninguna)")

        # ---------------- Cálculo principal ----------------
        # Q(x) sin normalizar, para cada valor x de la variable de consulta.
        Q: Dict[str, float] = {}
        for valor_x in nodo_consulta.valores:
            self._escribir("")
            self._escribir(f"────── Calculando Q({variable}={valor_x}) ──────")
            Q[valor_x] = self._sumar_terminos(
                variable=variable,
                valor_x=valor_x,
                evidencia=evidencia,
                ocultas=ocultas,
                orden=orden,
            )
            self._escribir(f"  >> Q({variable}={valor_x}) = {Q[valor_x]:.10f}")

        # ---------------- Normalización ----------------
        total = sum(Q.values())
        if total == 0:
            raise ZeroDivisionError(
                "La probabilidad total es cero: revise la evidencia y las tablas de probabilidad."
            )
        alpha = 1.0 / total
        distribucion = {v: p * alpha for v, p in Q.items()}

        self._escribir("")
        self._escribir("────── Normalización ──────")
        self._escribir(f"  Σ_x Q({variable}=x) = {total:.10f}")
        self._escribir(f"  α = 1 / {total:.10f} = {alpha:.10f}")
        self._escribir(f"Distribución posterior P({variable} | evidencia):")
        for v, p in distribucion.items():
            self._escribir(f"  P({variable}={v} | e) = {p:.6f}")

        return distribucion

    def obtener_detalle(self) -> str:
        """Devuelve el detalle acumulado de la última consulta."""
        return "\n".join(self.detalle)

    # ------------------------------------------------------------------ #
    # Núcleo iterativo: suma de términos del sumatorio
    # ------------------------------------------------------------------ #
    def _sumar_terminos(
        self,
        variable: str,
        valor_x: str,
        evidencia: Dict[str, str],
        ocultas: List[Nodo],
        orden: List[Nodo],
    ) -> float:
        """
        Suma todos los términos del sumatorio Σ_y P(X=x, e, Y=y),
        recorriendo iterativamente el producto cartesiano de los
        dominios de las variables ocultas.

        Para cada combinación construye una asignación completa y
        calcula el producto de las probabilidades condicionales de
        cada nodo dadas las asignaciones a sus padres (factorización
        de la red Bayesiana).
        """
        # Combinaciones: lista de tuplas con un valor por cada oculta,
        # en el mismo orden que 'ocultas'.
        if ocultas:
            dominios = [n.valores for n in ocultas]
            combinaciones = list(product(*dominios))
        else:
            # Sin ocultas: una única "combinación vacía".
            combinaciones = [tuple()]

        suma = 0.0
        for idx, combo in enumerate(combinaciones, start=1):
            # 1) Construir la asignación completa de todas las variables.
            asignacion: Dict[str, str] = {variable: valor_x}
            asignacion.update(evidencia)
            for nodo_oculta, val in zip(ocultas, combo):
                asignacion[nodo_oculta.nombre] = val

            # 2) Calcular el término conjunto como producto de factores.
            #    Recorremos en orden topológico para una lectura clara.
            factores_str: List[str] = []
            termino = 1.0
            for nodo in orden:
                v = asignacion[nodo.nombre]
                vp = tuple(asignacion[p.nombre] for p in nodo.padres)
                p = nodo.probabilidad(v, vp)
                termino *= p
                if nodo.padres:
                    cond = " | " + ", ".join(
                        f"{padre.nombre}={asignacion[padre.nombre]}"
                        for padre in nodo.padres
                    )
                else:
                    cond = ""
                factores_str.append(f"P({nodo.nombre}={v}{cond})={p:.4f}")

            # 3) Escribir el término.
            descripcion_combo = (
                ", ".join(f"{n.nombre}={v}" for n, v in zip(ocultas, combo))
                if ocultas else "(sin ocultas)"
            )
            self._escribir(f"  [{idx:>3}] {descripcion_combo}")
            self._escribir(f"        " + " * ".join(factores_str))
            self._escribir(f"        = {termino:.10f}")

            suma += termino

        if ocultas:
            self._escribir(f"        Σ términos = {suma:.10f}")
        return suma

    # ------------------------------------------------------------------ #
    # Utilidad de escritura
    # ------------------------------------------------------------------ #
    def _escribir(self, mensaje: str) -> None:
        """Agrega una línea al detalle si el detalle está habilitado."""
        if self.generar_detalle:
            self.detalle.append(mensaje)
