from __future__ import annotations

from sdge_microgrid.constants import C_DEG, DT, W_CRIT, W_FLEX
from sdge_microgrid.tariffs import grid_cost


def compute_reward(
    *,
    g: float,
    p_crit: float,
    p_flex: float,
    u_shed: float,
    p_pv: float,
    p_batt: float,
    c_buy: float,
    w_flex: float = W_FLEX,
    w_crit: float = W_CRIT,
    dt: float = DT,
    soc: float | None = None,
    rho: float | None = None,
    w_flex_island: float | None = None,
    w_reserve: float = 0.0,
    soc_reserve: float = 0.55,
    rho_reserve_threshold: float = 0.25,
) -> tuple[float, dict]:
    """Risk-aware reward with critical-first island allocation and optional reserve shaping.

    When islanded, available local power is allocated to critical load first; any
    remainder may serve un-shed flexible load. Flex-shed cost is reduced while
    islanded so rationing is cheaper than depleting the battery. Optional
    ``w_reserve`` penalizes SoC below ``soc_reserve`` only while **grid-tied**
    with high rho (pre-outage reserve) — not while islanded (avoids hoarding).
    """
    u_shed = float(min(1.0, max(0.0, u_shed)))
    p_flex_req = (1.0 - u_shed) * p_flex

    if g >= 0.5:
        c_grid = grid_cost(p_crit + p_flex_req - p_pv - p_batt, c_buy, dt)
        l_crit = 0.0
        p_served = p_crit + p_flex_req
        flex_weight = w_flex
    else:
        c_grid = 0.0
        p_avail = p_pv + max(p_batt, 0.0)
        p_crit_served = min(p_crit, p_avail)
        l_crit = (p_crit - p_crit_served) * dt
        remain = p_avail - p_crit_served
        p_flex_served = min(p_flex_req, remain)
        p_served = p_crit_served + p_flex_served
        # Shedding while islanded should be cheap vs critical shortfall.
        flex_weight = w_flex if w_flex_island is None else float(w_flex_island)

    c_deg = C_DEG * abs(p_batt) * dt
    c_flex = flex_weight * (u_shed * p_flex * dt)
    c_crit = w_crit * l_crit

    c_reserve = 0.0
    if soc is not None and w_reserve > 0.0 and g >= 0.5:
        if rho is not None and float(rho) >= rho_reserve_threshold:
            c_reserve = w_reserve * max(0.0, float(soc_reserve) - float(soc))

    reward = -(c_grid + c_deg + c_flex + c_crit + c_reserve)
    info = {
        "p_served": p_served,
        "p_net": p_served - p_pv - p_batt,
        "c_grid": c_grid,
        "c_deg": c_deg,
        "c_flex": c_flex,
        "l_crit": l_crit,
        "c_crit": c_crit,
        "c_reserve": c_reserve,
    }
    return float(reward), info
