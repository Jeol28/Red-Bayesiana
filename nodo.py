"""
Módulo nodo
===========
Define la clase Nodo, que representa una variable aleatoria discreta
dentro de una Red Bayesiana.

Cada Nodo conoce:
- su nombre (identificador único en la red),
- los valores (estados) que puede tomar,
- la lista de nodos padres (predecesores directos),
- la lista de nodos hijos (sucesores directos),
- su Tabla de Probabilidad Condicional.

La tabla de probabilidad se almacena como un diccionario donde la clave
es una tupla con los valores de los padres en el mismo orden que aparecen
en self.padres, y el valor es otro diccionario {valor_nodo: probabilidad}.
"""

from __future__ import annotations
from typing import Dict, List, Tuple


class Nodo:
    """Representa una variable aleatoria discreta en una Red Bayesiana."""

    def __init__(self, nombre: str, valores: List[str] | None = None):
        """Identificador único del nodo dentro de la red."""
        self.nombre: str = nombre

        """Lista de estados/valores que puede tomar la variable.
        Si no se especifican, se irán deduciendo a partir de las filas
        de la tabla de probabilidad durante la carga. Mantenerla vacía
        evita contaminar dominios no binarios con valores por defecto."""
        self.valores: List[str] = list(valores) if valores is not None else []

        """Bandera que indica si los valores fueron declarados explícitamente
        por el usuario (vía 'valores=...'). En ese caso son inmutables
        y se valida que la tabla de probabilidad solo use esos valores."""
        self.dominio_explicito: bool = valores is not None

        """Lista de nodos padre. Se mantiene ordenada por orden de inserción
        porque la tabla de probabilidad depende del orden de los padres."""
        self.padres: List["Nodo"] = []

        """Lista de nodos hijo. Se mantiene ordenada por orden de inserción."""
        self.hijos: List["Nodo"] = []

        """Tabla de probabilidad condicional.
        Estructura: { tupla_valores_padres : { valor_nodo : probabilidad } }"""
        self.tabla: Dict[Tuple[str, ...], Dict[str, float]] = {}

    # ------------------------------------------------------------------ #
    # Manipulación de la estructura
    # ------------------------------------------------------------------ #
    def agregar_padre(self, padre: "Nodo") -> None:
        """Agrega un nodo padre evitando duplicados."""
        if padre not in self.padres:
            self.padres.append(padre)

    def agregar_hijo(self, hijo: "Nodo") -> None:
        """Agrega un nodo hijo evitando duplicados."""
        if hijo not in self.hijos:
            self.hijos.append(hijo)

    def es_raiz(self) -> bool:
        """Indica si el nodo no tiene padres (es raíz del DAG)."""
        return len(self.padres) == 0

    # ------------------------------------------------------------------ #
    # Manipulación de la tabla de probabilidad
    # ------------------------------------------------------------------ #
    def set_probabilidad(
        self, valores_padres: Tuple[str, ...], distribucion: Dict[str, float]
    ) -> None:
        """
        Asigna la distribución de probabilidad del nodo dada una
        configuración específica de sus padres.

        Parámetros:
            valores_padres: tupla con los valores de los padres en el
                            mismo orden que self.padres.
            distribucion:   diccionario {valor_nodo: probabilidad}.
        """
        # Validación: la suma debe ser aproximadamente 1.
        suma = sum(distribucion.values())
        if abs(suma - 1.0) > 1e-6:
            raise ValueError(
                f"La distribución para el nodo '{self.nombre}' con padres "
                f"{valores_padres} suma {suma}, debe sumar 1."
            )
        self.tabla[tuple(valores_padres)] = dict(distribucion)

    def probabilidad(self, valor: str, valores_padres: Tuple[str, ...]) -> float:
        """
        Devuelve P(self = valor | padres = valores_padres).

        Lanza KeyError si la combinación no se encuentra en la tabla.
        """
        clave = tuple(valores_padres)
        if clave not in self.tabla:
            raise KeyError(
                f"No existe entrada en la tabla de probabilidad del nodo '{self.nombre}' "
                f"para la configuración de padres {clave}."
            )
        if valor not in self.tabla[clave]:
            raise KeyError(
                f"El valor '{valor}' no está definido en la tabla de probabilidad del nodo "
                f"'{self.nombre}' para padres {clave}."
            )
        return self.tabla[clave][valor]

    # ------------------------------------------------------------------ #
    # Representación textual
    # ------------------------------------------------------------------ #
    def __repr__(self) -> str:
        return f"Nodo({self.nombre}, valores={self.valores})"
