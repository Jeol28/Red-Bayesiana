"""
Módulo motor_inferencia
=======================
Implementa la Inferencia por Enumeración para Redes Bayesianas.

¿Cómo funciona?
---------------
Queremos saber qué tan probable es cada valor de una variable
dado lo que ya observamos (la evidencia).

Para eso, el motor considera todas las combinaciones posibles
de las variables que no conocemos (las ocultas) y suma las
probabilidades de cada escenario compatible con la evidencia.

Al final, los valores obtenidos se normalizan para que sumen 1
y así obtener la distribución de probabilidad buscada.

Pasos principales:

    para cada valor posible de la variable de consulta:
        recorrer todas las combinaciones de las variables ocultas
            asignar un valor a cada variable de la red
            multiplicar las probabilidades de cada nodo dadas sus asignaciones
            acumular ese producto
    normalizar los acumulados y devolver el resultado

La versión iterativa evita la recursión y hace que cada paso
del cálculo sea fácil de seguir en el detalle.
"""

from __future__ import annotations
from itertools import product
from typing import Dict, List, Tuple

from nodo import Nodo
from red_bayesiana import RedBayesiana


class MotorInferencia:
    """Calcula probabilidades en una Red Bayesiana por enumeración de casos."""

    def __init__(self, red: RedBayesiana, generar_detalle: bool = True):
        """Red Bayesiana sobre la que se realizan las consultas."""
        self.red: RedBayesiana = red

        """Si es True, se acumulan líneas de detalle para mostrar el proceso."""
        self.generar_detalle: bool = generar_detalle

        """Líneas del detalle generado en la última llamada a consultar()."""
        self.detalle: List[str] = []

    # ------------------------------------------------------------------ #
    # Consulta principal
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
        # ---------------- Verificar que los datos de entrada sean válidos ----------------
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
        orden = self.red.orden_topologico()  # padres siempre antes que hijos

        # Las ocultas son todas las variables que no son la consulta ni la evidencia.
        ocultas: List[Nodo] = [
            n for n in orden if n.nombre != variable and n.nombre not in evidencia
        ]

        # ---------------- Encabezado del detalle ----------------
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

        # ---------------- Acumular un valor por cada estado posible de la consulta ----------------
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

        # ---------------- Normalizar para que los valores sumen 1 ----------------
        total = sum(Q.values())
        if total == 0:
            raise ZeroDivisionError(
                "La probabilidad total es cero: revise la evidencia y las tablas de probabilidad."
            )
        alpha = 1.0 / total
        distribucion = {v: p * alpha for v, p in Q.items()}

        self._escribir("")
        self._escribir("────── Normalización ──────")
        self._escribir(f"  Suma de Q = {total:.10f}")
        self._escribir(f"  Factor de normalización α = 1 / {total:.10f} = {alpha:.10f}")
        self._escribir(f"Distribución final P({variable} | evidencia):")
        for v, p in distribucion.items():
            self._escribir(f"  P({variable}={v} | e) = {p:.6f}")

        return distribucion

    def obtener_detalle(self) -> str:
        """Devuelve el detalle completo de la última consulta como texto."""
        return "\n".join(self.detalle)

    # ------------------------------------------------------------------ #
    # Suma de todos los escenarios posibles para un valor de la consulta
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
        Recorre todas las combinaciones de valores de las variables ocultas
        y acumula la probabilidad de cada escenario completo.

        Cada escenario asigna un valor a todas las variables de la red y
        multiplica las probabilidades de cada nodo según esa asignación.
        """
        # Generar todas las combinaciones posibles de las variables ocultas.
        # Si no hay ocultas, hay un único escenario con asignación vacía.
        if ocultas:
            dominios = [n.valores for n in ocultas]
            combinaciones = list(product(*dominios))
        else:
            combinaciones = [tuple()]

        suma = 0.0
        for idx, combo in enumerate(combinaciones, start=1):
            # 1) Armar el escenario: asignar un valor a cada variable de la red.
            asignacion: Dict[str, str] = {variable: valor_x}
            asignacion.update(evidencia)
            for nodo_oculta, val in zip(ocultas, combo):
                asignacion[nodo_oculta.nombre] = val

            # 2) Multiplicar las probabilidades de todos los nodos en este escenario.
            #    Se recorre en orden topológico para que cada nodo encuentre
            #    los valores de sus padres ya definidos en la asignación.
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

            # 3) Escribir este escenario en el detalle.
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
