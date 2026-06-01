"""Ejemplo del prototipo de Hopfield con matriz pseudoinversa.

Usa los mismos patrones que ejemplo_hebb.py pero entrena con la regla
[W] = [U]([U]^T[U])^-1[U]^T, que no exige ortogonalidad estricta.
"""

from __future__ import annotations

import numpy as np

from hopfield import (
    ascii_a_vector,
    aplicar_ruido,
    entrenar_pseudoinversa,
    evolucionar,
    imprimir_imagen,
)
from patrones import ANCHO, CRUZ, ROMBO


def main():
    patron_rombo = ascii_a_vector(ROMBO)
    patron_cruz = ascii_a_vector(CRUZ)
    patrones = np.vstack([patron_rombo, patron_cruz])

    W = entrenar_pseudoinversa(patrones)

    # Misma entrada que el ejemplo de Hebb para poder comparar.
    entrada = aplicar_ruido(patron_rombo, porcentaje=18, semilla=7)

    historia, energias = evolucionar(entrada, W, max_ciclos=10)

    print("=== Aprendizaje por matriz pseudoinversa ===")
    print(f"Patrones almacenados: {patrones.shape[0]}")
    print(f"Dimension de la red:  {patrones.shape[1]} neuronas\n")

    for ciclo, (estado, e) in enumerate(zip(historia, energias)):
        titulo = (
            f"Ciclo {ciclo} -- energia = {e:+.2f}"
            if ciclo > 0
            else f"Entrada ruidosa -- energia = {e:+.2f}"
        )
        imprimir_imagen(estado, ANCHO, titulo)
        print()

    coincide = np.array_equal(historia[-1], patron_rombo)
    print(f"¿Recupera el patron original? {'si' if coincide else 'no'}")


if __name__ == "__main__":
    main()
