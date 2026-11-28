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


def test_finetune_config_survival_knobs():
    cfg = yaml.safe_load(Path("configs/finetune.yaml").read_text())
    assert cfg["resume"] is True
    assert cfg["w_crit"] >= 50.0
    assert cfg["w_reserve"] > 0.0
    assert cfg["scenario"] == "mix"
    assert cfg["highrisk_prob"] >= 0.5
    assert cfg["results_dir"] == "results_finetune"
    assert cfg["train_timesteps"] == 300000
