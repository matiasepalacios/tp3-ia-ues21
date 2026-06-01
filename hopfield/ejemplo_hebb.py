"""Ejemplo del prototipo de Hopfield con aprendizaje de Hebb.

Almacena el patrón ROMBO + escuadra de referencia, le inyecta ruido
y muestra la secuencia de estados hasta la estabilización. La salida
es la que luego se incluye como ejemplo en el informe del TP3.
"""

from __future__ import annotations

import numpy as np

from hopfield import (
    ascii_a_vector,
    aplicar_ruido,
    entrenar_hebb,
    evolucionar,
    imprimir_imagen,
)
from patrones import ANCHO, CRUZ, ROMBO


def main():
    patron_rombo = ascii_a_vector(ROMBO)
    patron_cruz = ascii_a_vector(CRUZ)
    patrones = np.vstack([patron_rombo, patron_cruz])

    W = entrenar_hebb(patrones)

    # Entrada degradada: rombo + 18% de ruido.
    entrada = aplicar_ruido(patron_rombo, porcentaje=18, semilla=7)

    historia, energias = evolucionar(entrada, W, max_ciclos=10)

    print("=== Aprendizaje de Hebb ===")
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
