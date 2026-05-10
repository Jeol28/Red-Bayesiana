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
- su Tabla de Probabilidad Condicional (CPT).

La CPT se almacena como un diccionario donde la clave es una tupla
con los valores de los padres en el mismo orden que aparecen en
self.padres, y el valor es otro diccionario {valor_nodo: probabilidad}.

Ejemplo de CPT para un nodo "Alarma" con padres ("Robo", "Terremoto"):

    {
        ("V", "V"): {"V": 0.95, "F": 0.05},
        ("V", "F"): {"V": 0.94, "F": 0.06},
        ("F", "V"): {"V": 0.29, "F": 0.71},
        ("F", "F"): {"V": 0.001, "F": 0.999},
    }

Para un nodo raíz (sin padres) la única clave es la tupla vacía ().
"""

from __future__ import annotations
from typing import Dict, List, Tuple


class Nodo:
    """Representa una variable aleatoria discreta en una Red Bayesiana."""

    def __init__(self, nombre: str, valores: List[str] | None = None):
        # Identificador único del nodo dentro de la red.
        self.nombre: str = nombre
        # Lista de estados/valores que puede tomar la variable.
        # Si no se especifican, se irán deduciendo a partir de las filas
        # de la CPT durante la carga. Mantenerla vacía evita contaminar
        # dominios no binarios con valores por defecto.
        self.valores: List[str] = list(valores) if valores is not None else []
        # Bandera que indica si los valores fueron declarados explícitamente
        # por el usuario (vía 'valores=...'). En ese caso son inmutables
        # y se valida que la CPT solo use esos valores.
        self.dominio_explicito: bool = valores is not None
        # Padres y hijos se mantienen como listas para preservar el orden de
        # inserción, lo cual es importante porque la CPT depende del orden
        # de los padres.
        self.padres: List["Nodo"] = []
        self.hijos: List["Nodo"] = []
        # Tabla de probabilidad condicional (CPT).
        # Estructura: { tupla_valores_padres : { valor_nodo : probabilidad } }
        self.cpt: Dict[Tuple[str, ...], Dict[str, float]] = {}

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
    # Manipulación de la CPT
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
        self.cpt[tuple(valores_padres)] = dict(distribucion)

    def probabilidad(self, valor: str, valores_padres: Tuple[str, ...]) -> float:
        """
        Devuelve P(self = valor | padres = valores_padres).

        Lanza KeyError si la combinación no se encuentra en la CPT.
        """
        clave = tuple(valores_padres)
        if clave not in self.cpt:
            raise KeyError(
                f"No existe entrada en la CPT del nodo '{self.nombre}' "
                f"para la configuración de padres {clave}."
            )
        if valor not in self.cpt[clave]:
            raise KeyError(
                f"El valor '{valor}' no está definido en la CPT del nodo "
                f"'{self.nombre}' para padres {clave}."
            )
        return self.cpt[clave][valor]

    # ------------------------------------------------------------------ #
    # Representación textual
    # ------------------------------------------------------------------ #
    def __repr__(self) -> str:
        return f"Nodo({self.nombre}, valores={self.valores})"
