"""SDG&E-proxy metrics for CityLearn Challenge 2023 rollouts."""

from __future__ import annotations

from typing import Any


def critical_survival_rate(infos: list[dict[str, Any]]) -> float:
    """Share of non-shiftable (critical) energy met during outage hours (%)."""
    crit_island = 0.0
    unmet = 0.0
    for info in infos:
        if float(info.get("g", 1.0)) >= 0.5:
            continue
        crit_island += float(info.get("p_crit", 0.0))
        unmet += float(info.get("l_crit", 0.0))
    if crit_island <= 0.0:
        return 100.0
    return 100.0 * max(0.0, crit_island - unmet) / crit_island


def weekly_net_economic_cost(infos: list[dict[str, Any]]) -> float:
    """Sum of CityLearn net electricity costs (SDG&E TOU baked into pricing.csv)."""
    return float(sum(float(i.get("c_grid", 0.0)) for i in infos))


def island_hours(infos: list[dict[str, Any]]) -> int:
    return int(sum(1 for i in infos if float(i.get("g", 1.0)) < 0.5))


def summarize_infos(infos: list[dict[str, Any]]) -> dict[str, float]:
    return {
        "critical_survival_rate": critical_survival_rate(infos),
        "weekly_net_economic_cost": weekly_net_economic_cost(infos),
        "island_hours": float(island_hours(infos)),
        "episode_steps": float(len(infos)),
        "mean_reward": float(sum(float(i.get("reward", 0.0)) for i in infos) / max(1, len(infos))),
    }
