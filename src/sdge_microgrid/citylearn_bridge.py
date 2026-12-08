"""CityLearn Option B helpers: Fontana data + SDG&E TOU + CityLearn outages as PSPS."""

from __future__ import annotations

from pathlib import Path
from typing import Any

DEFAULT_SCHEMA = Path("data/raw/citylearn_fontana_sdge/schema.json")


def make_citylearn_env(
    schema: str | Path = DEFAULT_SCHEMA,
    *,
    central_agent: bool = True,
    **kwargs: Any,
):
    """Construct ``CityLearnEnv`` from a prepared schema (see prepare script)."""
    try:
        from citylearn.citylearn import CityLearnEnv
    except ImportError as exc:
        raise ImportError(
            "CityLearn is not installed. pip install 'sdge-microgrid[citylearn]'"
        ) from exc

    path = Path(schema)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run: PYTHONPATH=src python scripts/prepare_citylearn_fontana_sdge.py"
        )
    return CityLearnEnv(str(path), central_agent=central_agent, **kwargs)


def sample_action(env) -> Any:
    """Sample a legal action whether CityLearn exposes a Box or list of Boxes."""
    space = env.action_space
    if isinstance(space, list):
        return [sp.sample() for sp in space]
    return space.sample()


def outage_hours(env) -> list[int]:
    """Per-building count of stochastic outage hours in the current episode signal."""
    hours = []
    for b in env.buildings:
        sig = getattr(b, "_Building__power_outage_signal", None)
        if sig is None:
            hours.append(int(sum(b.power_outage_signal)))
        else:
            hours.append(int(sig.sum()))
    return hours
