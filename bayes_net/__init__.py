"""
Paquete bayes_net
=================
Módulo que contiene las clases y utilidades para construir y consultar
Redes Bayesianas, así como el motor de inferencia por enumeración.

Clases principales:
- Nodo:               Representa un nodo (variable aleatoria) de la red.
- Arco:               Representa una dependencia dirigida entre dos nodos.
- RedBayesiana:       Grafo dirigido acíclico que agrupa nodos y arcos.
- MotorInferencia:    Implementa el algoritmo de inferencia por enumeración.
"""

from .nodo import Nodo
from .arco import Arco
from .red_bayesiana import RedBayesiana
from .motor_inferencia import MotorInferencia

__all__ = ["Nodo", "Arco", "RedBayesiana", "MotorInferencia"]
