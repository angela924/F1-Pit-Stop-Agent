import pytest

from f1strat.config import load_config
from f1strat.data.synthetic import generate_race
from f1strat.pipeline import build_environment


@pytest.fixture(scope="session")
def synthetic():
    laps, meta, truth = generate_race(seed=3)
    return laps, meta, truth


@pytest.fixture(scope="session")
def env(synthetic, tmp_path_factory):
    laps, meta, _ = synthetic
    tmp = tmp_path_factory.mktemp("f1")
    cfg = load_config(overrides={"data.source": "synthetic", "data.processed_dir": str(tmp / "processed"),
                                 "evaluation.results_dir": str(tmp / "results")})
    return build_environment(cfg, laps=laps, meta=meta)
