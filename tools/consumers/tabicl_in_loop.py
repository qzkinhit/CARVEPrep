"""Run the tabular comparison with TabICL for in-context preparation and evaluation."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import posttrain.tabpfn_lane.driver_io  # noqa: E402,F401  thread guards first
from carveprep.config import ConsumerEnd  # noqa: E402
from carveprep.models.tabicl_adapter import TabICLAdapter  # noqa: E402
from posttrain.tabpfn_lane import common  # noqa: E402
import posttrain.tabpfn_lane.f2_equal_budget_main as f2  # noqa: E402

N_ESTIMATORS = int(os.environ.get("TABICL_N_ESTIMATORS", "8"))
MODEL_SEED = int(os.environ.get("TABICL_MODEL_SEED", "0"))


def make_adapter(cfg, task_type: str = "classification") -> TabICLAdapter:
    return TabICLAdapter(device=cfg.device, n_estimators=N_ESTIMATORS, task_type=task_type,
                         random_state=MODEL_SEED)


@dataclass
class SupportSetContext(common.StrategyContext):
    consumer: ConsumerEnd = ConsumerEnd.SUPPORT_SET


f2.make_adapter = make_adapter
f2.StrategyContext = SupportSetContext

if __name__ == "__main__":
    if not {"-h", "--help"} & set(sys.argv):
        assert "--consumers" in sys.argv and "support_set" in sys.argv, "this driver scores the support-set consumer only"
    raise SystemExit(f2.main())
