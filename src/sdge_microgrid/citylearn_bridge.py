"""CityLearn Challenge 2023 helpers: official dataset + SDG&E TOU + Challenge outages."""

from __future__ import annotations

from pathlib import Path
from typing import Any

DEFAULT_SCHEMA = Path("data/citylearn_challenge_2023_phase_2_local_evaluation/schema.json")
CITYLEARN_PIN = "2.1b12"


def make_citylearn_env(
    schema: str | Path = DEFAULT_SCHEMA,
    *,
    central_agent: bool | None = None,
    **kwargs: Any,
):
    """Construct ``CityLearnEnv`` from a prepared Challenge-2023 schema.

    Prefer the official pin: ``pip install 'CityLearn==2.1b12'``.
    """
    try:
        from citylearn.citylearn import CityLearnEnv
    except ImportError as exc:
        raise ImportError(
            f"CityLearn is not installed. Official Challenge 2023 stack "
            f"(separate Python 3.10 env recommended):\n"
            f"  pip install 'CityLearn=={CITYLEARN_PIN}'\n"
            f"  bash scripts/run_citylearn2023.sh scripts/prepare_citylearn_2023_sdge.py --smoke"
        ) from exc

    path = Path(schema)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run: PYTHONPATH=src python scripts/prepare_citylearn_2023_sdge.py"
        )

    init_kwargs = dict(kwargs)
    if central_agent is not None:
        init_kwargs["central_agent"] = central_agent
    return CityLearnEnv(str(path), **init_kwargs)


def sample_action(env) -> Any:
    """Sample a legal action whether CityLearn exposes a Box or list of Boxes."""
    space = env.action_space
    if isinstance(space, list):
        return [sp.sample() for sp in space]
    return space.sample()


def outage_hours(env) -> list[int]:
    """Per-building count of stochastic outage hours in the episode signal."""
    hours = []
    for b in env.buildings:
        sig = getattr(b, "_Building__power_outage_signal", None)
        if sig is None:
            hours.append(int(sum(b.power_outage_signal)))
        else:
            hours.append(int(sig.sum()))
    return hours
