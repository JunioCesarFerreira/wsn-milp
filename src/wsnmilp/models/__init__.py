"""Registro dos modelos: nome -> (classe de parâmetros, função de construção)."""
from .mobile import MobileParams, build_mobile
from .target import TargetParams, build_target

MODELS = {
    "mobile": (MobileParams, build_mobile),
    "target": (TargetParams, build_target),
}

__all__ = ["MODELS", "MobileParams", "TargetParams", "build_mobile", "build_target"]
