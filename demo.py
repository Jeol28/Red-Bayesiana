"""
demo.py
=======
Script no interactivo que ejecuta consultas de muestra sobre la red
de ejemplo (Métodos Probabilísticos) e imprime: estructura, CPTs,
trazas de inferencia y resultados.
"""

import os
from bayes_net import RedBayesiana, MotorInferencia


def ejecutar(nombre, ruta_est, ruta_cpt, consultas):
    print("\n" + "#" * 70)
    print(f"# Red: {nombre}")
    print("#" * 70)

    red = RedBayesiana(nombre=nombre)
    red.cargar_estructura(ruta_est)
    red.cargar_cpts(ruta_cpt)

    print(red.mostrar_estructura())
    print()
    print(red.mostrar_cpts())

    motor = MotorInferencia(red, generar_traza=True)
    for variable, evidencia in consultas:
        print("\n" + "-" * 70)
        print(f"Consulta: P({variable} | {evidencia})")
        print("-" * 70)
        dist = motor.consultar(variable, evidencia)
        print(motor.obtener_traza())
        print("\nResultado normalizado:")
        for v, p in dist.items():
            print(f"   P({variable}={v} | e) = {p:.6f}")


def main():
    base = os.path.join(os.path.dirname(__file__), "ejemplos")
    ejecutar(
        "MetodosProbabilisticos",
        os.path.join(base, "ejemplo_estructura.txt"),
        os.path.join(base, "ejemplo_probabilidades.txt"),
        consultas=[
            ("Appointment", {}),
            ("Appointment", {"Rain": "heavy"}),
            ("Rain", {"Train": "delayed"}),
        ],
    )


if __name__ == "__main__":
    main()
