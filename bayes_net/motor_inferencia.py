"""
Módulo motor_inferencia
=======================
Implementa el algoritmo de Inferencia por Enumeración para Redes
Bayesianas, siguiendo el pseudocódigo de Russell & Norvig
("Artificial Intelligence: A Modern Approach", capítulo 14).

La idea general:
- Dada una variable de consulta X, una evidencia e (asignaciones
  conocidas) y la red Bayesiana, se calcula P(X | e) sumando sobre
  todas las posibles asignaciones de las variables ocultas Y:

      P(X | e) = α * Σ_y P(X, e, y)

  donde la probabilidad conjunta se factoriza usando la red:

      P(x1,...,xn) = Π_i P(xi | padres(Xi))

- Para evitar repetir cálculos se recorre la red en orden topológico,
  acumulando el producto de probabilidades.

Adicionalmente, esta implementación genera una traza textual detallada
que permite verificar paso a paso el funcionamiento del algoritmo.
"""

from __future__ import annotations
from typing import Dict, List, Tuple

from .nodo import Nodo
from .red_bayesiana import RedBayesiana


class MotorInferencia:
    """Motor de inferencia exacta por enumeración."""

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
        # Validaciones básicas
        if variable not in self.red.nodos:
            raise KeyError(f"La variable de consulta '{variable}' no existe en la red.")
        if variable in evidencia:
            raise ValueError(
                f"La variable de consulta '{variable}' no puede aparecer "
                "también como evidencia."
            )
        for ev in evidencia:
            if ev not in self.red.nodos:
                raise KeyError(f"La variable de evidencia '{ev}' no existe en la red.")

        nodo_consulta = self.red.nodos[variable]
        self.traza = []
        self._log(f"=== Inferencia por Enumeración ===")
        self._log(f"Variable de consulta: {variable}")
        self._log(f"Evidencia: {evidencia if evidencia else '(ninguna)'}")
        self._log(f"Variables ocultas: " + ", ".join(
            n for n in self._orden() if n != variable and n not in evidencia
        ) or "Variables ocultas: (ninguna)")

        # Distribución no normalizada Q(X)
        Q: Dict[str, float] = {}
        for valor_x in nodo_consulta.valores:
            self._log("")
            self._log(f"-> Calculando para {variable}={valor_x}")
            evidencia_extendida = dict(evidencia)
            evidencia_extendida[variable] = valor_x
            variables = self._orden()
            Q[valor_x] = self._enumerar_todo(variables, evidencia_extendida, profundidad=1)
            self._log(f"   Q({variable}={valor_x}) = {Q[valor_x]:.10f}")

        # Normalización: α = 1 / Σ Q(x)
        total = sum(Q.values())
        if total == 0:
            raise ZeroDivisionError(
                "La probabilidad total es cero: revise la evidencia y las CPTs."
            )
        distribucion = {v: p / total for v, p in Q.items()}

        self._log("")
        self._log(f"Suma sin normalizar = {total:.10f}")
        self._log(f"Factor de normalización α = 1/{total:.10f} = {1/total:.10f}")
        self._log("Distribución posterior P({} | evidencia):".format(variable))
        for v, p in distribucion.items():
            self._log(f"   P({variable}={v} | e) = {p:.6f}")

        return distribucion

    def obtener_traza(self) -> str:
        """Devuelve la traza acumulada de la última consulta."""
        return "\n".join(self.traza)

    # ------------------------------------------------------------------ #
    # Núcleo del algoritmo
    # ------------------------------------------------------------------ #
    def _enumerar_todo(
        self,
        variables: List[str],
        evidencia: Dict[str, str],
        profundidad: int,
    ) -> float:
        """
        Implementa ENUMERATE-ALL(vars, e) de Russell & Norvig.

        - Si no quedan variables, devuelve 1.0.
        - Si la primera variable Y tiene un valor en e, devuelve
          P(y | padres(Y)) * ENUMERATE-ALL(rest, e).
        - Si Y no está en e (es oculta), suma sobre sus posibles valores:
          Σ_y P(y | padres(Y)) * ENUMERATE-ALL(rest, e ∪ {Y=y}).
        """
        sangria = "   " * profundidad

        if not variables:
            self._log(f"{sangria}base: no quedan variables -> retorna 1.0")
            return 1.0

        Y_nombre = variables[0]
        resto = variables[1:]
        Y = self.red.nodos[Y_nombre]
        valores_padres = tuple(evidencia[p.nombre] for p in Y.padres)

        if Y_nombre in evidencia:
            y = evidencia[Y_nombre]
            p_y = Y.probabilidad(y, valores_padres)
            self._log(
                f"{sangria}{Y_nombre}={y} (evidencia)  P({Y_nombre}={y}"
                + (f" | {self._fmt_padres(Y, valores_padres)}" if Y.padres else "")
                + f") = {p_y:.6f}"
            )
            sub = self._enumerar_todo(resto, evidencia, profundidad + 1)
            resultado = p_y * sub
            self._log(f"{sangria}-> {p_y:.6f} * {sub:.10f} = {resultado:.10f}")
            return resultado
        else:
            self._log(f"{sangria}{Y_nombre} oculta: sumar sobre sus valores")
            total = 0.0
            for y in Y.valores:
                p_y = Y.probabilidad(y, valores_padres)
                self._log(
                    f"{sangria}  {Y_nombre}={y}  P({Y_nombre}={y}"
                    + (f" | {self._fmt_padres(Y, valores_padres)}" if Y.padres else "")
                    + f") = {p_y:.6f}"
                )
                evidencia_y = dict(evidencia)
                evidencia_y[Y_nombre] = y
                sub = self._enumerar_todo(resto, evidencia_y, profundidad + 2)
                contrib = p_y * sub
                self._log(
                    f"{sangria}  contribución para {Y_nombre}={y}: "
                    f"{p_y:.6f} * {sub:.10f} = {contrib:.10f}"
                )
                total += contrib
            self._log(f"{sangria}-> Σ = {total:.10f}")
            return total

    # ------------------------------------------------------------------ #
    # Utilidades
    # ------------------------------------------------------------------ #
    def _orden(self) -> List[str]:
        """Devuelve los nombres de los nodos en orden topológico."""
        return [n.nombre for n in self.red.orden_topologico()]

    def _fmt_padres(self, nodo: Nodo, valores_padres: Tuple[str, ...]) -> str:
        """Formatea la asignación de los padres como 'P1=v1, P2=v2'."""
        return ", ".join(
            f"{p.nombre}={v}" for p, v in zip(nodo.padres, valores_padres)
        )

    def _log(self, mensaje: str) -> None:
        """Agrega una línea a la traza si la traza está habilitada."""
        if self.generar_traza:
            self.traza.append(mensaje)
