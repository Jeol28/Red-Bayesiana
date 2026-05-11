"""
demo.py
=======
Script no interactivo que ejecuta consultas de muestra sobre las redes
de ejemplo (Alarma y Cesped Mojado) e imprime: estructura, CPTs,
trazas de inferencia y resultados. Sirve para validar rápidamente que
el motor produce los valores esperados.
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
        os.path.join(base, "cs50_estructura.txt"),
        os.path.join(base, "cs50_cpts.txt"),
        consultas=[
            # Probabilidad a priori de llegar a la cita.
            ("Appointment", {}),
            # Dada lluvia intensa, ¿cuál es la probabilidad de asistir?
            ("Appointment", {"Rain": "heavy"}),
            # Dado que el tren llegó tarde, ¿cuánto llovió?
            ("Rain", {"Train": "delayed"}),
        ],
    )

    ejecutar(
        "Alarma",
        os.path.join(base, "alarma_estructura.txt"),
        os.path.join(base, "alarma_cpts.txt"),
        consultas=[
            # Consulta clásica del libro: P(Robo | JuanLlama=V, MariaLlama=V)
            # Resultado esperado aprox: V=0.284, F=0.716
            ("Robo", {"JuanLlama": "V", "MariaLlama": "V"}),
            # Probabilidad a priori de Alarma
            ("Alarma", {}),
        ],
    )

    ejecutar(
        "CespedMojado",
        os.path.join(base, "clima_estructura.txt"),
        os.path.join(base, "clima_cpts.txt"),
        consultas=[
            # ¿Llovió, dado que el césped está mojado?
            ("Lluvia", {"CespedMojado": "V"}),
        ],
    )

    ejecutar(
        "Ternario",
        os.path.join(base, "ternario_estructura.txt"),
        os.path.join(base, "ternario_cpts.txt"),
        consultas=[
            # Dominios NO binarios: valida la genericidad del motor.
            ("Tiempo", {"Trafico": "Alto"}),
        ],
    )


if __name__ == "__main__":
    main()
