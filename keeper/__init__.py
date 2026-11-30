"""MadKeeper: a G1 goalkeeper trained with PPO in mjlab. mjlab imports this package to register the tasks."""
from mjlab.tasks.registry import register_mjlab_task

from keeper.task import env_cfg, ppo_cfg

register_mjlab_task(task_id="Keeper", env_cfg=env_cfg(), play_env_cfg=env_cfg(play=True), rl_cfg=ppo_cfg())

# the motor A/B: the same task with springs twice as stiff
register_mjlab_task(task_id="Keeper-Stiff", env_cfg=env_cfg(stiff=2.0), play_env_cfg=env_cfg(stiff=2.0, play=True),
                    rl_cfg=ppo_cfg("keeper_stiff"))
