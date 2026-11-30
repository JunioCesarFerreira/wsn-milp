"""
Grandezas geométricas de pré-processamento comuns aos modelos.
Ver docs/notation.md para as definições.
"""
from __future__ import annotations

import numpy as np


def dist(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(p) - np.asarray(q)))


def in_comm_range(d: float, R_comm: float) -> bool:
    """A_ij = 1  <=>  0 < d_ij <= R_comm."""
    return 0.0 < d <= R_comm


def capacity(d: float, R_comm: float, C0: float, kdecay: float) -> float:
    """
    Capacidade nominal do enlace (grandeza analítica de planejamento):

        C_ij = C0 * ( max{0, 1 - kdecay * d / R_comm} )^2

    O corte em zero fica DENTRO do quadrado e a distância é normalizada por
    R_comm (ver docs/decisions.md, D-004). Não é uma estimativa física de vazão:
    não deriva da capacidade de Shannon e não incorpora ruído, modulação,
    contenção, perdas ou retransmissões.
    """
    dbar = d / R_comm
    return C0 * max(0.0, 1.0 - kdecay * dbar) ** 2


def energy_cost(d: float, R_comm: float, R_inter: float) -> float:
    """
    Custo de enlace e_ij:
        d^2,                 se 0 < d <= R_comm
        (R_inter - d)^2,     se R_comm < d <= R_inter
        0,                   caso contrário.

    Como os arcos só existem para d <= R_comm, na prática apenas o primeiro
    ramo é usado pelos modelos atuais (ver docs/decisions.md, D-009).
    """
    if 0.0 < d <= R_comm:
        return d ** 2
    if R_comm < d <= R_inter:
        return (R_inter - d) ** 2
    return 0.0
