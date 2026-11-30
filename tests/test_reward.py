from sdge_microgrid.reward import compute_reward


def test_grid_tied_import_cost_only():
    r, info = compute_reward(
        g=1.0,
        p_crit=2.0,
        p_flex=1.0,
        u_shed=0.0,
        p_pv=1.0,
        p_batt=0.0,
        c_buy=0.691,
        w_flex=1.5,
        w_crit=25.0,
    )
    assert abs(r - (-1.382)) < 1e-9
    assert info["l_crit"] == 0.0
    assert abs(info["c_grid"] - 1.382) < 1e-9


def test_islanded_unmet_critical_penalty():
    r, info = compute_reward(
        g=0.0,
        p_crit=2.0,
        p_flex=1.0,
        u_shed=0.0,
        p_pv=0.0,
        p_batt=0.0,
        c_buy=0.691,
        w_flex=1.5,
        w_crit=25.0,
        w_flex_island=1.5,
    )
    assert abs(info["l_crit"] - 2.0) < 1e-9
    assert abs(r - (-50.0)) < 1e-9


def test_flex_shed_penalty_and_degradation():
    r, info = compute_reward(
        g=1.0,
        p_crit=1.0,
        p_flex=2.0,
        u_shed=0.5,
        p_pv=0.0,
        p_batt=4.0,
        c_buy=0.374,
        w_flex=1.5,
        w_crit=25.0,
    )
    assert abs(info["c_deg"] - 0.08) < 1e-9
    assert abs(info["c_flex"] - 1.5) < 1e-9
    assert abs(r - (-1.48)) < 1e-9


def test_islanded_battery_discharge_covers_critical():
    r, info = compute_reward(
        g=0.0,
        p_crit=2.0,
        p_flex=1.0,
        u_shed=1.0,
        p_pv=1.0,
        p_batt=1.5,
        c_buy=0.691,
        w_flex=1.5,
        w_crit=25.0,
        w_flex_island=0.25,
    )
    assert info["l_crit"] == 0.0
    # deg + island flex shed cost (w_flex_island * 1.0 * 1.0)
    assert abs(r - (-(0.02 * 1.5 + 0.25 * 1.0))) < 1e-9


def test_island_critical_first_when_power_tight():
    # avail=2 covers critical exactly; unshed flex gets nothing; no L_crit
    r, info = compute_reward(
        g=0.0,
        p_crit=2.0,
        p_flex=3.0,
        u_shed=0.0,
        p_pv=0.0,
        p_batt=2.0,
        c_buy=0.691,
        w_flex=1.5,
        w_crit=25.0,
        w_flex_island=0.25,
    )
    assert info["l_crit"] == 0.0
    assert abs(info["p_served"] - 2.0) < 1e-9


def test_reserve_penalty_when_rho_high_and_soc_low():
    r, info = compute_reward(
        g=1.0,
        p_crit=1.0,
        p_flex=0.0,
        u_shed=0.0,
        p_pv=0.0,
        p_batt=0.0,
        c_buy=0.374,
        w_flex=1.5,
        w_crit=25.0,
        soc=0.35,
        rho=0.5,
        w_reserve=10.0,
        soc_reserve=0.55,
    )
    assert abs(info["c_reserve"] - 2.0) < 1e-9  # 10 * (0.55-0.35)
    assert abs(info["c_grid"] - 0.374) < 1e-9
    assert abs(r - (-(0.374 + 2.0))) < 1e-9


def test_reserve_not_applied_while_islanded():
    """Reserve is grid-tied + high-rho only (do not reinforce islanded hoarding)."""
    _, info = compute_reward(
        g=0.0,
        p_crit=1.0,
        p_flex=0.0,
        u_shed=1.0,
        p_pv=0.0,
        p_batt=1.0,
        c_buy=0.691,
        w_flex=1.5,
        w_crit=25.0,
        soc=0.35,
        rho=0.9,
        w_reserve=10.0,
        soc_reserve=0.55,
    )
    assert info["c_reserve"] == 0.0
