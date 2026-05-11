"""
Módulo red_bayesiana
====================
Define la clase RedBayesiana, que agrupa los nodos formando un grafo
dirigido acíclico (DAG). Provee métodos para:

- cargar la red completa (estructura y tablas de probabilidad) desde
  un único archivo de texto,
- mostrar la estructura y las tablas de probabilidad en formato texto,
- obtener un orden topológico necesario para la inferencia.

Las relaciones entre nodos (arcos) se representan directamente en las
listas nodo.padres y nodo.hijos de cada Nodo, sin una clase separada,
ya que no se necesita ningún comportamiento ni dato adicional
asociado al arco en sí.

Formato del archivo de red
---------------------------
Un mismo archivo contiene primero los arcos y luego los bloques de
probabilidad. Las líneas de arco usan '->' y pueden aparecer en
cualquier parte del archivo fuera de un bloque NODO:

    Rain -> Maintenance
    Rain -> Train

    NODO Rain valores=none, light, heavy
    | none=0.7, light=0.2, heavy=0.1

    NODO Maintenance valores=yes, no
    PADRES Rain
    none  | yes=0.4, no=0.6
    light | yes=0.2, no=0.8
"""

from __future__ import annotations
from typing import Dict, List, Tuple
import os

from nodo import Nodo


class RedBayesiana:
    """Grafo dirigido acíclico que modela una Red Bayesiana."""

    def __init__(self):
        self.nodos: Dict[str, Nodo] = {}

    # ------------------------------------------------------------------ #
    # Construcción de la red
    # ------------------------------------------------------------------ #
    def obtener_o_crear_nodo(
        self, nombre: str, valores: List[str] | None = None
    ) -> Nodo:
        """Devuelve el nodo con el nombre dado, creándolo si no existe."""
        if nombre not in self.nodos:
            self.nodos[nombre] = Nodo(nombre, valores)
        elif valores is not None:
            nodo = self.nodos[nombre]
            nodo.valores = list(valores)
            nodo.dominio_explicito = True
        return self.nodos[nombre]

    def agregar_arco(self, nombre_padre: str, nombre_hijo: str) -> None:
        """Crea (si hace falta) los nodos y registra la dependencia padre -> hijo."""
        padre = self.obtener_o_crear_nodo(nombre_padre)
        hijo = self.obtener_o_crear_nodo(nombre_hijo)
        padre.agregar_hijo(hijo)
        hijo.agregar_padre(padre)

    def contar_arcos(self) -> int:
        """Devuelve la cantidad total de arcos (dependencias) de la red."""
        return sum(len(nodo.hijos) for nodo in self.nodos.values())

    # ------------------------------------------------------------------ #
    # Carga desde archivo único
    # ------------------------------------------------------------------ #
    def cargar_red(self, ruta_archivo: str) -> None:
        """Carga la red completa desde un único archivo de texto.

        El archivo puede contener, en cualquier orden:
        - Líneas de arco:  Padre -> Hijo
        - Bloques NODO con sus filas de probabilidad.
        """
        if not os.path.isfile(ruta_archivo):
            raise FileNotFoundError(f"Archivo no encontrado: {ruta_archivo}")

        with open(ruta_archivo, "r", encoding="utf-8") as f:
            lineas = f.readlines()

        nodo_actual: Nodo | None = None
        padres_declarados: List[str] | None = None

        for nro, linea_cruda in enumerate(lineas, start=1):
            linea = linea_cruda.strip()
            if not linea or linea.startswith("#"):
                continue

            # ------------------------------------------------------ #
            # Línea de arco: Padre -> Hijo
            # ------------------------------------------------------ #
            if "->" in linea:
                nodo_actual = None
                padres_declarados = None
                partes = [p.strip() for p in linea.split("->")]
                if len(partes) == 2 and all(partes):
                    self.agregar_arco(partes[0], partes[1])
                else:
                    raise ValueError(
                        f"Línea {nro}: arco no válido: '{linea_cruda.rstrip()}'"
                    )
                continue

            tokens_inicio = linea.split(None, 1)
            palabra_clave = tokens_inicio[0].upper()

            # ------------------------------------------------------ #
            # Encabezado de bloque: NODO <nombre> [valores=...]
            # ------------------------------------------------------ #
            if palabra_clave == "NODO":
                if len(tokens_inicio) < 2:
                    raise ValueError(
                        f"Línea {nro}: se esperaba el nombre del nodo después de 'NODO'."
                    )
                resto = tokens_inicio[1].strip()
                valores: List[str] | None = None
                if "valores=" in resto.lower():
                    idx = resto.lower().index("valores=")
                    nombre_nodo = resto[:idx].strip()
                    lista_valores = resto[idx + len("valores="):].strip()
                    valores = [v.strip() for v in lista_valores.split(",") if v.strip()]
                else:
                    nombre_nodo = resto
                nodo_actual = self.obtener_o_crear_nodo(nombre_nodo, valores)
                padres_declarados = None
                continue

            # ------------------------------------------------------ #
            # Declaración de padres: PADRES p1, p2, ...
            # ------------------------------------------------------ #
            if palabra_clave == "PADRES":
                if nodo_actual is None:
                    raise ValueError(
                        f"Línea {nro}: 'PADRES' fuera de un bloque NODO."
                    )
                contenido = tokens_inicio[1] if len(tokens_inicio) > 1 else ""
                padres_declarados = [p.strip() for p in contenido.split(",") if p.strip()]
                for np in padres_declarados:
                    if self.obtener_o_crear_nodo(np) not in nodo_actual.padres:
                        self.agregar_arco(np, nodo_actual.nombre)
                continue

            # ------------------------------------------------------ #
            # Fila de tabla: vp1, vp2 | val1=p1, val2=p2
            # ------------------------------------------------------ #
            if "|" in linea:
                if nodo_actual is None:
                    raise ValueError(
                        f"Línea {nro}: fila de tabla de probabilidad sin un bloque NODO previo."
                    )
                izq, der = linea.split("|", 1)
                valores_padres: Tuple[str, ...] = (
                    tuple() if izq.strip() == ""
                    else tuple(v.strip() for v in izq.split(","))
                )

                if len(valores_padres) != len(nodo_actual.padres):
                    raise ValueError(
                        f"Línea {nro}: el nodo '{nodo_actual.nombre}' tiene "
                        f"{len(nodo_actual.padres)} padres, pero se recibieron "
                        f"{len(valores_padres)} valores: {valores_padres}."
                    )

                distribucion: Dict[str, float] = {}
                for asignacion in der.split(","):
                    asignacion = asignacion.strip()
                    if not asignacion:
                        continue
                    if "=" not in asignacion:
                        raise ValueError(
                            f"Línea {nro}: se esperaba 'valor=prob' en '{asignacion}'."
                        )
                    val, prob = asignacion.split("=", 1)
                    distribucion[val.strip()] = float(prob.strip())

                if nodo_actual.dominio_explicito:
                    extras = set(distribucion.keys()) - set(nodo_actual.valores)
                    if extras:
                        raise ValueError(
                            f"Línea {nro}: el nodo '{nodo_actual.nombre}' "
                            f"tiene dominio explícito {nodo_actual.valores}, "
                            f"pero se usaron valores no declarados: {sorted(extras)}."
                        )
                else:
                    for v in distribucion.keys():
                        if v not in nodo_actual.valores:
                            nodo_actual.valores.append(v)

                for padre, vp in zip(nodo_actual.padres, valores_padres):
                    if padre.valores and vp not in padre.valores:
                        raise ValueError(
                            f"Línea {nro}: valor '{vp}' no pertenece al "
                            f"dominio {padre.valores} del padre '{padre.nombre}'."
                        )

                nodo_actual.set_probabilidad(valores_padres, distribucion)
                continue

            raise ValueError(
                f"Línea {nro} no se pudo interpretar: '{linea_cruda.rstrip()}'"
            )

        self.orden_topologico()
        self._validar_probabilidades_completas()

    # ------------------------------------------------------------------ #
    # Validación interna
    # ------------------------------------------------------------------ #
    def _validar_probabilidades_completas(self) -> None:
        """Verifica que cada nodo tenga su tabla de probabilidad totalmente definida."""
        for nodo in self.nodos.values():
            for combo in self._combinaciones_padres(nodo):
                if combo not in nodo.tabla:
                    raise ValueError(
                        f"La tabla de probabilidad del nodo '{nodo.nombre}' no define la "
                        f"combinación de padres {combo}."
                    )

    def _combinaciones_padres(self, nodo: Nodo) -> List[Tuple[str, ...]]:
        """Genera todas las combinaciones de valores de los padres de 'nodo'."""
        if not nodo.padres:
            return [tuple()]
        combos: List[Tuple[str, ...]] = [tuple()]
        for padre in nodo.padres:
            nuevos: List[Tuple[str, ...]] = []
            for c in combos:
                for v in padre.valores:
                    nuevos.append(c + (v,))
            combos = nuevos
        return combos

    # ------------------------------------------------------------------ #
    # Orden topológico (necesario para enumeración)
    # ------------------------------------------------------------------ #
    def orden_topologico(self) -> List[Nodo]:
        """Devuelve los nodos en orden topológico (padres antes que hijos)."""
        grado_entrada: Dict[str, int] = {n: len(nodo.padres) for n, nodo in self.nodos.items()}
        cola: List[Nodo] = [self.nodos[n] for n, g in grado_entrada.items() if g == 0]
        orden: List[Nodo] = []

        while cola:
            cola.sort(key=lambda x: x.nombre)
            actual = cola.pop(0)
            orden.append(actual)
            for hijo in actual.hijos:
                grado_entrada[hijo.nombre] -= 1
                if grado_entrada[hijo.nombre] == 0:
                    cola.append(hijo)

        if len(orden) != len(self.nodos):
            raise ValueError(
                "La red contiene un ciclo: no es un grafo acíclico dirigido válido."
            )
        return orden

    # ------------------------------------------------------------------ #
    # Visualización en texto
    # ------------------------------------------------------------------ #
    def mostrar_estructura(self) -> str:
        """Devuelve una descripción textual de la estructura de la red."""
        lineas: List[str] = []
        lineas.append("=== Estructura de la red ===")
        lineas.append(f"Nodos ({len(self.nodos)}): "
                      + ", ".join(sorted(self.nodos.keys())))

        arcos: List[str] = []
        for nodo in self.orden_topologico():
            for hijo in nodo.hijos:
                arcos.append(f"  {nodo.nombre} -> {hijo.nombre}")
        lineas.append(f"Arcos ({len(arcos)}):")
        lineas.extend(arcos)

        lineas.append("")
        lineas.append("Recorrido topológico (padres antes que hijos):")
        for nodo in self.orden_topologico():
            if nodo.es_raiz():
                pred = "(raíz, sin predecesores)"
            else:
                pred = "predecesores: " + ", ".join(p.nombre for p in nodo.padres)
            lineas.append(f"  - {nodo.nombre}  {pred}")
        return "\n".join(lineas)

    def mostrar_probabilidades(self) -> str:
        """Devuelve una descripción textual de todas las tablas de probabilidad de la red."""
        lineas: List[str] = []
        lineas.append("=== Tablas de Probabilidad Condicional ===")
        for nodo in self.orden_topologico():
            lineas.append("")
            cabecera = f"P({nodo.nombre}"
            if nodo.padres:
                cabecera += " | " + ", ".join(p.nombre for p in nodo.padres)
            cabecera += ")"
            lineas.append(cabecera)

            cols_padres = [p.nombre for p in nodo.padres]
            cols_valores = [f"{nodo.nombre}={v}" for v in nodo.valores]
            encabezado = " | ".join(cols_padres + cols_valores)
            lineas.append("  " + encabezado)
            lineas.append("  " + "-" * len(encabezado))

            for combo in self._combinaciones_padres(nodo):
                fila_padres = list(combo)
                fila_probs = [f"{nodo.tabla[combo][v]:.4f}" for v in nodo.valores]
                lineas.append("  " + " | ".join(fila_padres + fila_probs))
        return "\n".join(lineas)
