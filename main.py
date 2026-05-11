"""
main.py
=======
Punto de entrada de la aplicación. Permite cargar la estructura y las
tablas de probabilidad de una Red Bayesiana desde archivos, mostrar la
red en formato texto y realizar consultas de inferencia por enumeración.

Uso:
    python main.py [estructura.txt probabilidades.txt]

Si no se pasan argumentos, se utiliza el ejemplo de clase incluido
en la carpeta 'ejemplos/'. El programa entra en un menú interactivo
donde el usuario puede:

  1) Mostrar la estructura de la red.
  2) Mostrar las tablas de probabilidad condicional.
  3) Realizar una consulta P(X | evidencia) con traza completa.
  4) Cargar otra red.
  0) Salir.
"""

import os
import sys
from typing import Dict

from red_bayesiana import RedBayesiana
from motor_inferencia import MotorInferencia


# ---------------------------------------------------------------------- #
# Carga de red
# ---------------------------------------------------------------------- #
def cargar_red(ruta_estructura: str, ruta_probabilidades: str) -> RedBayesiana:
    """Crea una RedBayesiana y carga estructura + probabilidades desde los archivos."""
    red = RedBayesiana()
    red.cargar_estructura(ruta_estructura)
    red.cargar_probabilidades(ruta_probabilidades)
    return red


# ---------------------------------------------------------------------- #
# Utilidades de interfaz por consola
# ---------------------------------------------------------------------- #
def leer_evidencia(red: RedBayesiana, variable_consulta: str) -> Dict[str, str]:
    """Solicita por consola la evidencia para la inferencia."""
    print("\nIngrese la evidencia en formato 'Nodo=Valor' separada por comas.")
    print("Por ejemplo: Rain=heavy, Train=delayed")
    print("Deje vacío si no hay evidencia.")
    print("Nodos disponibles (excluyendo la variable de consulta):")
    for nombre, nodo in red.nodos.items():
        if nombre == variable_consulta:
            continue
        print(f"  - {nombre}  valores posibles: {nodo.valores}")

    entrada = input("Evidencia> ").strip()
    evidencia: Dict[str, str] = {}
    if not entrada:
        return evidencia
    for parte in entrada.split(","):
        parte = parte.strip()
        if not parte:
            continue
        if "=" not in parte:
            raise ValueError(f"Formato inválido en '{parte}', se esperaba Nodo=Valor.")
        n, v = parte.split("=", 1)
        evidencia[n.strip()] = v.strip()
    return evidencia


def realizar_consulta(red: RedBayesiana) -> None:
    """Pide una variable de consulta y evidencia, ejecuta la inferencia."""
    print("\nNodos disponibles:", ", ".join(sorted(red.nodos.keys())))
    variable = input("Variable de consulta> ").strip()
    if variable not in red.nodos:
        print(f"[Error] La variable '{variable}' no existe en la red.")
        return
    try:
        evidencia = leer_evidencia(red, variable)
    except ValueError as e:
        print(f"[Error] {e}")
        return

    motor = MotorInferencia(red, generar_traza=True)
    try:
        distribucion = motor.consultar(variable, evidencia)
    except (KeyError, ValueError, ZeroDivisionError) as e:
        print(f"[Error] {e}")
        return

    print("\n--- TRAZA DE INFERENCIA ---")
    print(motor.obtener_traza())
    print("\n--- RESULTADO ---")
    print(f"P({variable} | {evidencia}) =")
    for v, p in distribucion.items():
        print(f"   {variable}={v}: {p:.6f}")


# ---------------------------------------------------------------------- #
# Menú principal
# ---------------------------------------------------------------------- #
def menu(red: RedBayesiana) -> RedBayesiana:
    """Bucle principal del menú interactivo."""
    while True:
        print("\n=========================================")
        print("  Motor de Inferencia por Enumeración")
        print("=========================================")
        print(" 1) Mostrar estructura de la red")
        print(" 2) Mostrar tablas de probabilidad")
        print(" 3) Realizar inferencia por enumeración")
        print(" 4) Cargar otra red desde archivos")
        print(" 0) Salir")
        opcion = input("Opción> ").strip()

        if opcion == "1":
            print()
            print(red.mostrar_estructura())
        elif opcion == "2":
            print()
            print(red.mostrar_probabilidades())
        elif opcion == "3":
            realizar_consulta(red)
        elif opcion == "4":
            est = input("Ruta del archivo de estructura> ").strip()
            prob = input("Ruta del archivo de probabilidades> ").strip()
            try:
                red = cargar_red(est, prob)
                print(f"[OK] Red cargada con {len(red.nodos)} nodos.")
            except (FileNotFoundError, ValueError) as e:
                print(f"[Error] {e}")
        elif opcion == "0":
            print("Hasta luego.")
            return red
        else:
            print("Opción inválida.")


# ---------------------------------------------------------------------- #
# Entry point
# ---------------------------------------------------------------------- #
def main() -> None:
    if len(sys.argv) >= 3:
        ruta_estructura = sys.argv[1]
        ruta_probabilidades = sys.argv[2]
    else:
        # Ejemplo por defecto: Red de Métodos Probabilísticos vista en
        # clase (Rain -> Maintenance -> Train -> Appointment).
        base = os.path.join(os.path.dirname(__file__), "ejemplos")
        ruta_estructura = os.path.join(base, "clase_estructura.txt")
        ruta_probabilidades = os.path.join(base, "clase_probabilidades.txt")

    print(f"Cargando red desde:\n  {ruta_estructura}\n  {ruta_probabilidades}")
    try:
        red = cargar_red(ruta_estructura, ruta_probabilidades)
    except (FileNotFoundError, ValueError) as e:
        print(f"[Error] {e}")
        sys.exit(1)

    print(f"[OK] Red cargada con {len(red.nodos)} nodos y {red.contar_arcos()} arcos.")
    menu(red)


if __name__ == "__main__":
    main()
