"""
Módulo motor_inferencia
=======================
Implementa el algoritmo de Inferencia por Enumeración para Redes
Bayesianas usando una **enumeración iterativa directa** sobre el
producto cartesiano de las variables ocultas (no la recursión
ENUMERATE-ALL del libro).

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
- produce una traza tabular clara: una fila por término del
  sumatorio,
- evita la indentación creciente y la recursión, que era lo que
  resultaba poco intuitivo en ENUMERATE-ALL.

El costo computacional es el mismo: O(d^n) en el peor caso, con
d = tamaño máximo de dominio y n = nº de variables ocultas. Lo
único que cambia es el control de flujo (bucles vs. recursión).
"""

from __future__ import annotations
from itertools import product
from typing import Dict, List, Tuple

from .nodo import Nodo
from .red_bayesiana import RedBayesiana


class MotorInferencia:
    """Motor de inferencia exacta por enumeración (versión iterativa)."""

    def __init__(self, red: RedBayesiana, generar_traza: bool = True):
        self.red: RedBayesiana = red
        # Si es True, se acumulan líneas de traza para mostrar el proceso.
        self.generar_traza: bool = generar_traza
        # Cada llamada a consultar() reinicia la traza.
        self.traza: List[str] = []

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

        # ---------------- Encabezado de traza ----------------
        self.traza = []
        self._log("=== Inferencia por Enumeración (iterativa) ===")
        self._log(f"Variable de consulta : {variable}  (dominio={nodo_consulta.valores})")
        self._log(f"Evidencia            : {evidencia if evidencia else '(ninguna)'}")
        if ocultas:
            self._log(
                "Variables ocultas    : "
                + ", ".join(f"{n.nombre} {n.valores}" for n in ocultas)
            )
            num_terminos = 1
            for n in ocultas:
                num_terminos *= len(n.valores)
            self._log(
                f"Términos a sumar por valor de '{variable}': {num_terminos} "
                f"(producto de tamaños de dominio de las ocultas)"
            )
        else:
            self._log("Variables ocultas    : (ninguna)")

        # ---------------- Cálculo principal ----------------
        # Q(x) sin normalizar, para cada valor x de la variable de consulta.
        Q: Dict[str, float] = {}
        for valor_x in nodo_consulta.valores:
            self._log("")
            self._log(f"────── Calculando Q({variable}={valor_x}) ──────")
            Q[valor_x] = self._sumar_terminos(
                variable=variable,
                valor_x=valor_x,
                evidencia=evidencia,
                ocultas=ocultas,
                orden=orden,
            )
            self._log(f"  >> Q({variable}={valor_x}) = {Q[valor_x]:.10f}")

        # ---------------- Normalización ----------------
        total = sum(Q.values())
        if total == 0:
            raise ZeroDivisionError(
                "La probabilidad total es cero: revise la evidencia y las CPTs."
            )
        alpha = 1.0 / total
        distribucion = {v: p * alpha for v, p in Q.items()}

        self._log("")
        self._log("────── Normalización ──────")
        self._log(f"  Σ_x Q({variable}=x) = {total:.10f}")
        self._log(f"  α = 1 / {total:.10f} = {alpha:.10f}")
        self._log(f"Distribución posterior P({variable} | evidencia):")
        for v, p in distribucion.items():
            self._log(f"  P({variable}={v} | e) = {p:.6f}")

        return distribucion

    def obtener_traza(self) -> str:
        """Devuelve la traza acumulada de la última consulta."""
        return "\n".join(self.traza)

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

            # 3) Loguear el término.
            descripcion_combo = (
                ", ".join(f"{n.nombre}={v}" for n, v in zip(ocultas, combo))
                if ocultas else "(sin ocultas)"
            )
            self._log(
                f"  [{idx:>3}] {descripcion_combo}"
            )
            self._log(
                f"        " + " * ".join(factores_str)
            )
            self._log(
                f"        = {termino:.10f}"
            )

            suma += termino

        if ocultas:
            self._log(f"        Σ términos = {suma:.10f}")
        return suma

    # ------------------------------------------------------------------ #
    # Utilidad de logging
    # ------------------------------------------------------------------ #
    def _log(self, mensaje: str) -> None:
        """Agrega una línea a la traza si la traza está habilitada."""
        if self.generar_traza:
            self.traza.append(mensaje)
