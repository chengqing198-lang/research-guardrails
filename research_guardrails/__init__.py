"""Audits for research data, manuscripts, and bibliographies."""

from importlib import import_module

__version__ = "1.2.0"

_EXPORTS = {
    "audit_figure": "fig_audit",
    "audit_figure_set": "fig_audit",
    "audit_split": "leakage",
    "assert_label_flip_invariance": "leakage",
    "audit_pretreatment_stratifier": "causal_hygiene",
    "audit_vintage_gap": "causal_hygiene",
    "audit_distance_support": "causal_hygiene",
    "audit_shortcut_decomposition": "repr_audit",
    "audit_frozen_catalogue": "repr_audit",
}
__all__ = ["__version__", *_EXPORTS]


def __getattr__(name):
    """Keep document-only CLI commands independent of numerical libraries."""
    if name not in _EXPORTS:
        raise AttributeError(name)
    function = getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
    globals()[name] = function
    return function
