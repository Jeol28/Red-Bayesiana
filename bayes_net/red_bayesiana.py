"""
Módulo red_bayesiana
====================
Define la clase RedBayesiana, que agrupa nodos y arcos formando un
grafo dirigido acíclico (DAG). Provee métodos para:

- cargar la estructura desde un archivo de texto,
- cargar las tablas de probabilidad condicional desde otro archivo,
- mostrar la estructura y las CPTs en formato texto,
- obtener un orden topológico necesario para la inferencia.

Formato del archivo de estructura
---------------------------------
Cada línea no vacía y que no comience con '#' especifica una relación
de dependencia entre dos nodos en la forma:

    Padre -> Hijo

También se admite el separador ',' por compatibilidad:

    Padre, Hijo

Los nodos raíz (sin padres) se pueden declarar opcionalmente con una
línea que solo contenga el nombre del nodo. Cualquier nodo mencionado
en una relación se crea automáticamente si no existe.

Ejemplo:

    # Estructura de la red de Alarma (Russell & Norvig)
    Robo -> Alarma
    Terremoto -> Alarma
    Alarma -> JuanLlama
    Alarma -> MariaLlama


Formato del archivo de CPTs
---------------------------
Se utiliza un formato por bloques, fácil de editar a mano. Cada bloque
comienza con la palabra clave 'NODO' seguida del nombre del nodo, y
opcionalmente la lista de valores que puede tomar. A continuación
aparecen las filas de la tabla con los valores de los padres separados
por '|' y la(s) probabilidad(es) del nodo.

Sintaxis (las claves son insensibles a mayúsculas/minúsculas):

    NODO <nombre> [valores=v1,v2,...]
    PADRES <p1>, <p2>, ...        # opcional: solo informativo / validación
    # Para nodos sin padres se omite el lado izquierdo del '|':
    | <valor1>=<prob>, <valor2>=<prob>, ...
    # Para nodos con padres:
    <vp1>, <vp2>, ... | <valor1>=<prob>, <valor2>=<prob>, ...

Ejemplo (siguiendo la red de Alarma con valores binarios V/F):

    NODO Robo
    | V=0.001, F=0.999

    NODO Terremoto
    | V=0.002, F=0.998

    NODO Alarma
    PADRES Robo, Terremoto
    V, V | V=0.95,  F=0.05
    V, F | V=0.94,  F=0.06
    F, V | V=0.29,  F=0.71
    F, F | V=0.001, F=0.999

    NODO JuanLlama
    PADRES Alarma
    V | V=0.90, F=0.10
    F | V=0.05, F=0.95

    NODO MariaLlama
    PADRES Alarma
    V | V=0.70, F=0.30
    F | V=0.01, F=0.99
"""

from __future__ import annotations
from typing import Dict, List, Tuple
import os

from .nodo import Nodo
from .arco import Arco


class RedBayesiana:
    """Grafo dirigido acíclico que modela una Red Bayesiana."""

    def __init__(self, nombre: str = "RedBayesiana"):
        self.nombre: str = nombre
        # Diccionario de nodos por nombre, para acceso O(1).
        self.nodos: Dict[str, Nodo] = {}
        # Lista de arcos de la red.
        self.arcos: List[Arco] = []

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
            # Si el nodo existía sin valores explícitos, los actualizamos.
            nodo = self.nodos[nombre]
            nodo.valores = list(valores)
            nodo.dominio_explicito = True
        return self.nodos[nombre]

    def agregar_arco(self, nombre_padre: str, nombre_hijo: str) -> None:
        """Crea (si hace falta) los nodos y registra el arco padre -> hijo."""
        padre = self.obtener_o_crear_nodo(nombre_padre)
        hijo = self.obtener_o_crear_nodo(nombre_hijo)
        # Mantener consistencia en la doble representación.
        padre.agregar_hijo(hijo)
        hijo.agregar_padre(padre)
        nuevo = Arco(padre, hijo)
        if nuevo not in self.arcos:
            self.arcos.append(nuevo)

    # ------------------------------------------------------------------ #
    # Carga desde archivos
    # ------------------------------------------------------------------ #
    def cargar_estructura(self, ruta_archivo: str) -> None:
        """Carga la estructura del DAG desde un archivo de texto."""
        if not os.path.isfile(ruta_archivo):
            raise FileNotFoundError(f"Archivo de estructura no encontrado: {ruta_archivo}")

        with open(ruta_archivo, "r", encoding="utf-8") as f:
            for nro, linea_cruda in enumerate(f, start=1):
                linea = linea_cruda.strip()
                # Saltar líneas vacías o comentarios.
                if not linea or linea.startswith("#"):
                    continue

                # Aceptar '->' o ',' como separador.
                if "->" in linea:
                    partes = [p.strip() for p in linea.split("->")]
                elif "," in linea:
                    partes = [p.strip() for p in linea.split(",")]
                else:
                    # Línea con un único nombre: declaración de nodo aislado.
                    partes = [linea]

                if len(partes) == 1 and partes[0]:
                    self.obtener_o_crear_nodo(partes[0])
                elif len(partes) == 2 and all(partes):
                    self.agregar_arco(partes[0], partes[1])
                else:
                    raise ValueError(
                        f"Línea {nro} del archivo de estructura no válida: '{linea_cruda.rstrip()}'"
                    )

        # Verificación de aciclicidad: si no hay orden topológico, hay ciclo.
        self.orden_topologico()  # lanza excepción si encuentra un ciclo

    def cargar_cpts(self, ruta_archivo: str) -> None:
        """Carga las tablas de probabilidad condicional desde un archivo."""
        if not os.path.isfile(ruta_archivo):
            raise FileNotFoundError(f"Archivo de CPTs no encontrado: {ruta_archivo}")

        with open(ruta_archivo, "r", encoding="utf-8") as f:
            lineas = f.readlines()

        nodo_actual: Nodo | None = None
        padres_declarados: List[str] | None = None

        for nro, linea_cruda in enumerate(lineas, start=1):
            linea = linea_cruda.strip()
            if not linea or linea.startswith("#"):
                continue

            tokens_inicio = linea.split(None, 1)
            palabra_clave = tokens_inicio[0].upper()

            # ------------------------------------------------------ #
            # Encabezado de un nuevo bloque: NODO <nombre> [valores=...]
            # ------------------------------------------------------ #
            if palabra_clave == "NODO":
                if len(tokens_inicio) < 2:
                    raise ValueError(
                        f"Línea {nro}: se esperaba el nombre del nodo después de 'NODO'."
                    )
                resto = tokens_inicio[1].strip()
                # Separar nombre y eventual cláusula valores=...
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
            # Declaración opcional de padres (para validación)
            # ------------------------------------------------------ #
            if palabra_clave == "PADRES":
                if nodo_actual is None:
                    raise ValueError(
                        f"Línea {nro}: 'PADRES' fuera de un bloque NODO."
                    )
                contenido = tokens_inicio[1] if len(tokens_inicio) > 1 else ""
                padres_declarados = [p.strip() for p in contenido.split(",") if p.strip()]
                # Si la estructura aún no tenía estos arcos, los creamos.
                for np in padres_declarados:
                    if self.obtener_o_crear_nodo(np) not in nodo_actual.padres:
                        self.agregar_arco(np, nodo_actual.nombre)
                continue

            # ------------------------------------------------------ #
            # Fila de CPT: "<vp1>, <vp2>, ... | v1=p1, v2=p2, ..."
            # ------------------------------------------------------ #
            if "|" in linea:
                if nodo_actual is None:
                    raise ValueError(
                        f"Línea {nro}: fila de CPT sin un bloque NODO previo."
                    )
                izq, der = linea.split("|", 1)
                # Valores de los padres
                if izq.strip() == "":
                    valores_padres: Tuple[str, ...] = tuple()
                else:
                    valores_padres = tuple(v.strip() for v in izq.split(","))

                # Validar cantidad de padres
                if len(valores_padres) != len(nodo_actual.padres):
                    raise ValueError(
                        f"Línea {nro}: el nodo '{nodo_actual.nombre}' tiene "
                        f"{len(nodo_actual.padres)} padres, pero se recibieron "
                        f"{len(valores_padres)} valores: {valores_padres}."
                    )

                # Distribución del nodo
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

                # Manejo del dominio del nodo:
                # - Si fue declarado explícitamente con 'valores=', se valida
                #   que la fila use exactamente esos valores.
                # - Si no, se infiere a partir de las filas (sin defaults
                #   contaminantes como 'V'/'F').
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

                # Validar también los valores de los padres contra su dominio.
                for padre, vp in zip(nodo_actual.padres, valores_padres):
                    if padre.valores and vp not in padre.valores:
                        raise ValueError(
                            f"Línea {nro}: valor '{vp}' no pertenece al "
                            f"dominio {padre.valores} del padre '{padre.nombre}'."
                        )

                nodo_actual.set_probabilidad(valores_padres, distribucion)
                continue

            raise ValueError(
                f"Línea {nro} del archivo de CPTs no se pudo interpretar: '{linea_cruda.rstrip()}'"
            )

        # Validación final: cada nodo debe tener todas las combinaciones
        # posibles de valores de sus padres definidas en la CPT.
        self._validar_cpts_completas()

    def _validar_cpts_completas(self) -> None:
        """Verifica que cada nodo tenga su CPT totalmente definida."""
        for nodo in self.nodos.values():
            combinaciones = self._combinaciones_padres(nodo)
            for combo in combinaciones:
                if combo not in nodo.cpt:
                    raise ValueError(
                        f"La CPT del nodo '{nodo.nombre}' no define la "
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
        """Devuelve los nodos en un orden topológico (padres antes que hijos)."""
        # Algoritmo de Kahn.
        grado_entrada: Dict[str, int] = {n: len(nodo.padres) for n, nodo in self.nodos.items()}
        cola: List[Nodo] = [self.nodos[n] for n, g in grado_entrada.items() if g == 0]
        orden: List[Nodo] = []

        while cola:
            # Para resultados deterministas, ordenamos por nombre.
            cola.sort(key=lambda x: x.nombre)
            actual = cola.pop(0)
            orden.append(actual)
            for hijo in actual.hijos:
                grado_entrada[hijo.nombre] -= 1
                if grado_entrada[hijo.nombre] == 0:
                    cola.append(hijo)

        if len(orden) != len(self.nodos):
            raise ValueError(
                "La red contiene un ciclo: no es un DAG válido."
            )
        return orden

    # ------------------------------------------------------------------ #
    # Visualización en texto
    # ------------------------------------------------------------------ #
    def mostrar_estructura(self) -> str:
        """Devuelve una descripción textual de la estructura de la red."""
        lineas: List[str] = []
        lineas.append(f"=== Estructura de la red '{self.nombre}' ===")
        lineas.append(f"Nodos ({len(self.nodos)}): "
                      + ", ".join(sorted(self.nodos.keys())))
        lineas.append(f"Arcos ({len(self.arcos)}):")
        for arco in self.arcos:
            lineas.append(f"  {arco.padre.nombre} -> {arco.hijo.nombre}")

        lineas.append("")
        lineas.append("Recorrido topológico (padres antes que hijos):")
        for nodo in self.orden_topologico():
            if nodo.es_raiz():
                pred = "(raíz, sin predecesores)"
            else:
                pred = "predecesores: " + ", ".join(p.nombre for p in nodo.padres)
            lineas.append(f"  - {nodo.nombre}  {pred}")
        return "\n".join(lineas)

    def mostrar_cpts(self) -> str:
        """Devuelve una descripción textual de todas las CPTs de la red."""
        lineas: List[str] = []
        lineas.append(f"=== Tablas de Probabilidad Condicional ({self.nombre}) ===")
        for nodo in self.orden_topologico():
            lineas.append("")
            cabecera = f"P({nodo.nombre}"
            if nodo.padres:
                cabecera += " | " + ", ".join(p.nombre for p in nodo.padres)
            cabecera += ")"
            lineas.append(cabecera)

            # Encabezado de la tabla
            cols_padres = [p.nombre for p in nodo.padres]
            cols_valores = [f"{nodo.nombre}={v}" for v in nodo.valores]
            encabezado = " | ".join(cols_padres + cols_valores)
            lineas.append("  " + encabezado)
            lineas.append("  " + "-" * len(encabezado))

            for combo in self._combinaciones_padres(nodo):
                fila_padres = list(combo)
                fila_probs = [f"{nodo.cpt[combo][v]:.4f}" for v in nodo.valores]
                lineas.append("  " + " | ".join(fila_padres + fila_probs))
        return "\n".join(lineas)
