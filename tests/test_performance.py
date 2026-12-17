from pathlib import Path

import numpy as np
import pytest

from armcontrol.model import SerialArm
from armcontrol.validation import (
    FK_PERFORMANCE_BUDGET,
    FK_SAMPLE_COUNT,
    FK_SAMPLE_SEED,
    benchmark_fk,
)

ROOT = Path(__file__).resolve().parents[1]


def load_arm(name):
    return SerialArm.from_json(ROOT / "configs" / "robots" / f"{name}.json")


@pytest.mark.performance
@pytest.mark.parametrize("name", ["arm6", "arm7"])
def test_fk_throughput_budget(name):
    result = benchmark_fk(load_arm(name), count=FK_SAMPLE_COUNT, seed=FK_SAMPLE_SEED)

    assert result.samples == FK_SAMPLE_COUNT
    assert result.elapsed_seconds < FK_PERFORMANCE_BUDGET
    assert np.isfinite(result.configurations_per_second)
    assert result.configurations_per_second > 0.0
