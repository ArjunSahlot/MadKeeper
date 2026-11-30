from mjlab.tasks.registry import register_mjlab_task

from .task import get_env_cfg, get_ppo_cfg


register_mjlab_task(
    task_id="Keeper",
    env_cfg=get_env_cfg(),
    play_env_cfg=get_env_cfg(play=True),
    rl_cfg=get_ppo_cfg(),
)

# same task but the motor springs are twice as stiff
register_mjlab_task(
    task_id="Keeper-Stiff",
    env_cfg=get_env_cfg(stiff=2.0),
    play_env_cfg=get_env_cfg(stiff=2.0, play=True),
    rl_cfg=get_ppo_cfg("keeper_stiff"),
)
