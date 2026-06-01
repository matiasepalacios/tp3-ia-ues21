# Prototipo de Hopfield — TP3 Inteligencia Artificial

Implementación del modelo de Hopfield para identificación de imágenes
sobre una grilla de 10×10 píxeles. Soporta las dos formas clásicas de
aprendizaje:

- Regla de Hebb.
- Matriz pseudoinversa.

## Estructura

- `hopfield.py` — núcleo de la red: codificación bipolar, entrenamiento,
  dinámica de actualización y función energía.
- `patrones.py` — patrones de referencia 10×10 (rombo + escuadra y
  cruz + escuadra).
- `ejemplo_hebb.py` — entrena con Hebb, inyecta ruido y muestra la
  secuencia de ciclos hasta estabilizarse.
- `ejemplo_pseudoinversa.py` — idéntico pero con matriz pseudoinversa.

## Requisitos

- Python 3.8 o superior.
- `numpy`.

## Ejecución

```bash
python3 ejemplo_hebb.py
python3 ejemplo_pseudoinversa.py
```

Cada script imprime los estados sucesivos de la red (en ASCII) junto
con el valor de la función energía por ciclo, confirmando al final si
se recuperó el patrón original.
