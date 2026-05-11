"""
Paquete bayes_net
=================
Módulo que contiene las clases y utilidades para construir y consultar
Redes Bayesianas, así como el motor de inferencia por enumeración.

Clases principales:
- Nodo:               Representa un nodo (variable aleatoria) de la red.
- RedBayesiana:       Grafo dirigido acíclico que agrupa los nodos.
- MotorInferencia:    Implementa el algoritmo de inferencia por enumeración.
"""

from .nodo import Nodo
from .red_bayesiana import RedBayesiana
from .motor_inferencia import MotorInferencia

__all__ = ["Nodo", "RedBayesiana", "MotorInferencia"]
