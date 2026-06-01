"""Patrones de referencia 10x10 para el prototipo de Hopfield.

Cada patrón es una lista de 10 cadenas de 10 caracteres. "X" representa
un píxel activo (+1) y "-" un píxel inactivo (-1).

El patrón principal es un cuadrado con vértices redondeados y rotado
45 grados (un rombo) que oficia de "aro" geométrico a identificar.
En el ángulo inferior izquierdo de cada patrón se mantiene una pequeña
escuadra invariable que opera como referencia de posición, en línea
con la consigna del TP.
"""

# ------------------------------------------------------------------
# Patrón principal: rombo con vértices redondeados + escuadra
# ------------------------------------------------------------------
ROMBO = [
    "----X-----",
    "---X-X----",
    "--X---X---",
    "-X-----X--",
    "X-------X-",
    "-X-----X--",
    "--X---X---",
    "---X-X----",
    "X---X-----",
    "XX--------",
]

# ------------------------------------------------------------------
# Segundo patrón ortogonal: cruz centrada + escuadra
# ------------------------------------------------------------------
CRUZ = [
    "----XX----",
    "----XX----",
    "----XX----",
    "----XX----",
    "XXXXXXXXXX",
    "XXXXXXXXXX",
    "----XX----",
    "----XX----",
    "X---XX----",
    "XX--XX----",
]

ANCHO = 10
ALTO = 10
