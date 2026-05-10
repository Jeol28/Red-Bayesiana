# Motor de Inferencia por Enumeración (Redes Bayesianas)

Proyecto 3 — Implementación en Python puro de:

- Estructura de una Red Bayesiana cargada desde archivos de texto.
- Lectura de Tablas de Probabilidad Condicional (CPTs) desde archivo.
- Motor de inferencia exacta por **enumeración** con traza detallada.

## Ejecución rápida

```bash
# Menú interactivo con la red de Métodos Probabilísticos vista en clase
# (Rain -> Maintenance -> Train -> Appointment)
python main.py

# Cargar otra red
python main.py ejemplos/clima_estructura.txt ejemplos/clima_cpts.txt

# Demo no interactivo (imprime estructura, CPTs, traza y resultados)
python demo.py
```

Documentación completa del proceso: ver [`DOCUMENTACION.md`](DOCUMENTACION.md).
