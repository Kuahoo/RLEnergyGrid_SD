from pathlib import Path

import yaml


def _cfg() -> dict:
    return yaml.safe_load(Path("configs/default.yaml").read_text())


def test_default_config_has_ppo_block():
    cfg = _cfg()
    assert cfg["ppo"]["batch_size"] == 64
    assert cfg["train_timesteps"] == 1000000


def test_default_config_has_sac_block():
    cfg = _cfg()
    assert cfg["sac"]["buffer_size"] == 100000
    assert cfg["n_seeds"] == 5
    assert cfg["scenario"] == "mix"
    assert cfg["device"] == "cuda"
    assert cfg["island_survival_shield"] is True


def test_finetune_config_survival_knobs():
    cfg = yaml.safe_load(Path("configs/finetune.yaml").read_text())
    assert cfg["resume"] is True
    assert cfg["w_crit"] >= 50.0
    assert cfg["w_reserve"] > 0.0
    assert cfg["scenario"] == "mix"
    assert cfg["highrisk_prob"] >= 0.5
    assert cfg["results_dir"] == "results_finetune"
    assert cfg["train_timesteps"] == 300000


def test_ppo_mix_config_from_scratch():
    cfg = yaml.safe_load(Path("configs/ppo_mix.yaml").read_text())
    assert cfg["resume"] is False
    assert cfg["results_dir"] == "results_ppo_mix"
    assert cfg["scenario"] == "mix"
    assert cfg["highrisk_prob"] >= 0.5
    assert cfg["w_crit"] >= 100.0
    assert cfg["w_reserve"] > 0.0
    assert cfg["soc_reserve"] >= 0.75
    assert cfg["ppo"]["ent_coef"] == 0.01
    assert cfg["train_timesteps"] == 1000000


def test_ppo_mix_overlay_preserves_data_dir_keys():
    """evaluate_all / train must merge default.yaml under ppo_mix.yaml."""
    base = _cfg()
    over = yaml.safe_load(Path("configs/ppo_mix.yaml").read_text())
    merged = {**base, **over, "ppo": {**base.get("ppo", {}), **over.get("ppo", {})}}
    assert merged["data_dir"] == "data/processed"
    assert merged["results_dir"] == "results_ppo_mix"
    assert merged["w_crit"] == 100.0
    assert merged["ppo"]["batch_size"] == 128
    assert merged["ppo"]["n_steps"] == 2048
