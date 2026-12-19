from legged_gym.utils.task_registry import task_registry
from .base.legged_robot import LeggedRobot
from .cyberdog.cyberdog_config import CyberdogFlatCfg, CyberdogFlatCfgPPO
from .cyberdog.cyberdog_rough_v8_config import CyberdogRoughV8Cfg, CyberdogRoughV8CfgPPO

task_registry.register("cyberdog_flat", LeggedRobot, CyberdogFlatCfg(), CyberdogFlatCfgPPO())
task_registry.register("cyberdog_rough", LeggedRobot, CyberdogRoughV8Cfg(), CyberdogRoughV8CfgPPO())
