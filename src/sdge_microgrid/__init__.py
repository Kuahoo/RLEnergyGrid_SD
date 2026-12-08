__version__ = "0.1.0"

# Register Gymnasium env when available (CityLearn 2.1b12 envs may omit gymnasium).
try:
    from sdge_microgrid.env import register as _register  # noqa: E402,F401
except ImportError:  # pragma: no cover
    _register = None
