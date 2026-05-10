"""
Módulo arco
===========
Define la clase Arco, que representa una dependencia dirigida entre
dos nodos de la Red Bayesiana (padre -> hijo).

Aunque la información de los arcos también se mantiene en las listas
self.padres y self.hijos de cada Nodo, contar con una clase Arco explícita
permite:
- representar la red como una colección de arcos para imprimir,
  serializar o exportar,
- adjuntar metadatos en el futuro (peso, etiqueta, etc.),
- cumplir con la consigna de modelar las entidades representativas
  de una Red Bayesiana mediante clases.
"""

from __future__ import annotations
from .nodo import Nodo


class Arco:
    """Dependencia dirigida entre un nodo padre y un nodo hijo."""

    def __init__(self, padre: Nodo, hijo: Nodo):
        # Nodo origen (causa).
        self.padre: Nodo = padre
        # Nodo destino (efecto).
        self.hijo: Nodo = hijo

    def __repr__(self) -> str:
        return f"Arco({self.padre.nombre} -> {self.hijo.nombre})"

    def __eq__(self, otro: object) -> bool:
        # Dos arcos son iguales si conectan los mismos nodos.
        if not isinstance(otro, Arco):
            return NotImplemented
        return self.padre is otro.padre and self.hijo is otro.hijo

    def __hash__(self) -> int:
        return hash((id(self.padre), id(self.hijo)))
