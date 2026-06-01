"""Modelo de Hopfield para identificación de imágenes 10x10.

Implementa las dos formas clásicas de aprendizaje:

    * Regla de Hebb:           [W] = sum_k ({x}_k {x}_k^T - [I])
    * Matriz pseudoinversa:    [W] = [U] ([U]^T [U])^-1 [U]^T

Dinámica de actualización síncrona con función signo bipolar
{ +1, -1 } y diagonal nula (sin autoconexiones). El proceso itera
hasta que el estado deja de cambiar o se alcanza un tope de ciclos.

Autor: Matías Palacios -- TP3 Inteligencia Artificial (UES21).
"""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------
# Utilidades de codificación de imágenes ASCII <-> vector bipolar.
# --------------------------------------------------------------------

PIXEL_ON = "X"
PIXEL_OFF = "-"


def ascii_a_vector(patron):
    """Convierte una imagen ASCII (lista de cadenas) en vector bipolar.

    Cada carácter "X" se mapea a +1 y cualquier otro a -1.
    """
    filas = [list(linea) for linea in patron]
    matriz = np.array(
        [[1 if c == PIXEL_ON else -1 for c in fila] for fila in filas],
        dtype=int,
    )
    return matriz.flatten()


def vector_a_ascii(vector, ancho):
    """Convierte un vector bipolar en lista de cadenas ASCII."""
    matriz = vector.reshape(-1, ancho)
    lineas = []
    for fila in matriz:
        lineas.append("".join(PIXEL_ON if v == 1 else PIXEL_OFF for v in fila))
    return lineas


def imprimir_imagen(vector, ancho, titulo=""):
    """Imprime una imagen bipolar con un título opcional."""
    if titulo:
        print(titulo)
    for linea in vector_a_ascii(vector, ancho):
        print("  " + linea)


# --------------------------------------------------------------------
# Aprendizaje: Hebb y matriz pseudoinversa.
# --------------------------------------------------------------------

def entrenar_hebb(patrones):
    """Calcula la matriz de pesos por la regla de Hebb.

    patrones -> matriz de q filas (cada fila un patrón bipolar).
    Devuelve W simétrica con diagonal nula.
    """
    U = np.asarray(patrones, dtype=float)
    n = U.shape[1]
    W = U.T @ U                       # suma de {x}_k {x}_k^T
    np.fill_diagonal(W, 0.0)          # anula la diagonal
    return W


def entrenar_pseudoinversa(patrones):
    """Calcula la matriz de pesos por matriz pseudoinversa.

    [W] = [U] ([U]^T [U])^-1 [U]^T
    Levanta una excepción si [U]^T [U] es singular.
    """
    U = np.asarray(patrones, dtype=float).T   # columnas = patrones
    gram = U.T @ U
    W = U @ np.linalg.inv(gram) @ U.T
    np.fill_diagonal(W, 0.0)
    return W


# --------------------------------------------------------------------
# Dinámica de la red.
# --------------------------------------------------------------------

def signo_bipolar(v):
    """Función de activación bipolar; mantiene el signo previo si v == 0."""
    return np.where(v >= 0, 1, -1)


def energia(estado, W):
    """Función energía de Hopfield E = -0.5 {x}^T [W] {x}."""
    x = np.asarray(estado, dtype=float)
    return float(-0.5 * x @ W @ x)


def evolucionar(estado_inicial, W, max_ciclos=20):
    """Itera la red hasta estabilizarse o agotar los ciclos.

    Devuelve la lista de estados (incluyendo el inicial) y la lista
    de valores de la función energía por ciclo.
    """
    estado = np.array(estado_inicial, dtype=int)
    historia = [estado.copy()]
    energias = [energia(estado, W)]
    for _ in range(max_ciclos):
        nuevo = signo_bipolar(W @ estado).astype(int)
        historia.append(nuevo.copy())
        energias.append(energia(nuevo, W))
        if np.array_equal(nuevo, estado):
            break
        estado = nuevo
    return historia, energias


# --------------------------------------------------------------------
# Ruido controlado para generar entradas degradadas.
# --------------------------------------------------------------------

def aplicar_ruido(vector, porcentaje, semilla=None):
    """Voltea un porcentaje de bits del vector (0..100)."""
    rng = np.random.default_rng(semilla)
    n = len(vector)
    cantidad = int(round(n * porcentaje / 100))
    indices = rng.choice(n, size=cantidad, replace=False)
    ruidoso = vector.copy()
    ruidoso[indices] *= -1
    return ruidoso
