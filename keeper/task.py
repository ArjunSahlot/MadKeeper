import math
import os

import torch
from mjlab.asset_zoo.robots import G1_ACTION_SCALE
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg, mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from . import rewards
from .mirror import KeeperPpoCfg
from .pitch import add_goal, get_ball_spec
from .robot import get_keeper_cfg
from .shots import ShooterCfg, get_palm_sensor_cfg, get_shooter, get_touch_sensor_cfg


# Observations
def ball_pos(env) -> torch.Tensor:
    # the exact ball, seen from the pelvis
    shooter = get_shooter(env)
    return shooter.get_relative(shooter.ball.data.root_link_pos_w - shooter.get_origins())


def ball_vel(env) -> torch.Tensor:
    shooter = get_shooter(env)
    return quat_apply_inverse(shooter.robot.data.root_link_quat_w, shooter.ball.data.root_link_lin_vel_w)


def privileged(env) -> torch.Tensor:
    # critic only: the real crossing point and timing, the actor has to figure these out itself
    shooter = get_shooter(env)
    kicked = shooter.kicked.float()[:, None]
    target = shooter.get_relative(shooter.target) * kicked
    eta = shooter.get_eta().clamp(-0.3, 3.0)[:, None] * kicked
    wait = (shooter.wait - shooter.get_time()).clamp(-0.3, 3.0)[:, None]
    return torch.cat([target, eta, kicked, wait, shooter.cue_error[:, None]], dim=1)


# Episode endings
def is_over(env, after: float) -> torch.Tensor:
    # the shot is decided: a goal, it bounced back out, or `after` s since it got to the keeper
    shooter = get_shooter(env)
    shooter.update_touches()  # every step, even if no reward needs it
    goal = shooter.is_goal()
    over = shooter.kicked & (goal | shooter.has_bounced() | (shooter.get_eta() < -after))
    # saved before the reset wipes it
    shooter.metrics["saved"][:] = torch.where(over, (~goal).float(), shooter.metrics["saved"])
    return over


def fell_waiting(env, limit_angle: float) -> torch.Tensor:
    # falling only ends the episode before the kick, diving is fine
    return mdp.bad_orientation(env, limit_angle) & ~get_shooter(env).kicked


def blew_up(env, max_joint_vel: float, max_body_vel: float, max_ball_vel: float) -> torch.Tensor:
    # physics went crazy but isn't nan yet (nan_detection only catches nan), stop it before the normalizer sees it
    shooter = get_shooter(env)
    robot, ball = shooter.robot.data, shooter.ball.data
    bad = (robot.joint_vel.abs() > max_joint_vel).any(dim=1)
    bad |= (robot.root_link_lin_vel_w.abs() > max_body_vel).any(dim=1)
    bad |= (robot.root_link_ang_vel_w.abs() > max_joint_vel).any(dim=1)
    bad |= (ball.root_link_lin_vel_w.abs() > max_ball_vel).any(dim=1)
    return bad


def get_env_cfg(stiff: float = 1.0, play: bool = False) -> ManagerBasedRlEnvCfg:
    actor = {
        "ang_vel": ObservationTermCfg(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2)),
        "gravity": ObservationTermCfg(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05)),
        "joint_pos": ObservationTermCfg(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01)),
        "joint_vel": ObservationTermCfg(func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5)),
        "actions": ObservationTermCfg(func=mdp.last_action),
        "ball_pos": ObservationTermCfg(func=ball_pos),
        "ball_vel": ObservationTermCfg(func=ball_vel),
        "cue": ObservationTermCfg(func=mdp.generated_commands, params={"command_name": "kick"}),
    }
    critic = {
        **actor,
        "lin_vel": ObservationTermCfg(func=mdp.base_lin_vel),
        "privileged": ObservationTermCfg(func=privileged),
    }
    for term in critic.values():  # the actor shares these objects so it gets clipped too
        term.clip = (-100.0, 100.0)

    scene = SceneCfg(
        terrain=TerrainEntityCfg(terrain_type="plane"),
        entities={"robot": get_keeper_cfg(stiff), "ball": EntityCfg(spec_fn=get_ball_spec)},
        env_spacing=6.0,
        spec_fn=add_goal,
        sensors=(get_touch_sensor_cfg(), get_palm_sensor_cfg()),
    )

    observations = {
        # the actor gets noise in training, never in play
        "actor": ObservationGroupCfg(actor, enable_corruption=not play, nan_policy="warn", nan_check_per_term=True),
        "critic": ObservationGroupCfg(critic, nan_policy="warn", nan_check_per_term=True),
    }

    # radians per unit of action stay the real G1 values when `stiff` changes
    actions = {
        "joints": JointPositionActionCfg(entity_name="robot", actuator_names=(".*",), scale=G1_ACTION_SCALE),
    }

    events = {
        "reset_base": EventTermCfg(
            func=mdp.reset_root_state_uniform,
            mode="reset",
            params={"pose_range": {}, "velocity_range": {}},
        ),
        "reset_joints": EventTermCfg(
            func=mdp.reset_joints_by_offset,
            mode="reset",
            params={
                "position_range": (-0.05, 0.05),
                "velocity_range": (0.0, 0.0),
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
            },
        ),
    }

    # mjlab multiplies every term by weight * dt (0.02 s)
    rewards_cfg = {
        "stance": RewardTermCfg(func=rewards.stance, weight=4.0, params={"std": 0.4, "free": 0.05}),
        "approach": RewardTermCfg(func=rewards.approach, weight=2.0, params={"std": 0.5}),
        "block": RewardTermCfg(func=rewards.block, weight=20.0, params={"std": 0.3, "window": 0.2}),
        "block_fine": RewardTermCfg(func=rewards.block, weight=20.0, params={"std": 0.08, "window": 0.1}),
        # other hand there too, std stays wide since two palms can't both be on the ball's center
        "both_hands": RewardTermCfg(func=rewards.block, weight=5.0, params={"std": 0.3, "window": 0.2, "palm": 1}),
        "save": RewardTermCfg(func=rewards.save, weight=500.0, params={"after": 0.6}),  # +10 per save
        # +5 more if a hand touched first with the palm, +2.5 with the edge, 0 with the back
        "hand_save": RewardTermCfg(func=rewards.hand_save, weight=250.0, params={"after": 0.6}),
        # up to +6 for both palms on the ball for the 0.6 s after it gets there, a deflection gets about 0.05
        "hold": RewardTermCfg(func=rewards.hold, weight=10.0, params={"std": 0.08}),
        # a 27 m/s ball costs 6 on the head and 2 on the torso, both less than a save so blocking still beats a goal
        "head_hit": RewardTermCfg(func=rewards.body_hit, weight=-300.0, params={"part": "head", "top_speed": 27.0}),
        "torso_hit": RewardTermCfg(func=rewards.body_hit, weight=-100.0, params={"part": "torso", "top_speed": 27.0}),
        # up to +1 per second of standing tall, a dive only gives up a few tenths
        "upright": RewardTermCfg(func=rewards.Upright, weight=1.0),
        # before the kick, -1.5 per second per 10 cm the palms are closer than 25 cm
        "hands_together": RewardTermCfg(func=rewards.hands_together, weight=-15.0, params={"free": 0.25}),
        # before the kick, -0.5 per second per cm the elbows are closer than 30 cm (test5 pinned them at 25 cm)
        "elbows_together": RewardTermCfg(func=rewards.ElbowsTogether, weight=-50.0, params={"free": 0.30}),
        "energy": RewardTermCfg(func=rewards.energy, weight=-0.001),  # -1 per kJ
        "action_rate": RewardTermCfg(func=rewards.action_rate, weight=-0.005, params={"limit": 2000.0}),
        "joint_limits": RewardTermCfg(func=rewards.joint_limits, weight=-1.0, params={"limit": 20.0}),
        # -0.002 per degree past a human's range per step, about 1.2 per shot for test3-quad's model_9999
        "human_range": RewardTermCfg(func=rewards.HumanRange, weight=-0.1, params={"power": 1.0}),
        "fell": RewardTermCfg(func=rewards.fell, weight=-200.0),  # -4 per fall
    }

    terminations = {
        "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
        "over": TerminationTermCfg(func=is_over, params={"after": 0.6}),
        "fell": TerminationTermCfg(func=fell_waiting, params={"limit_angle": math.radians(60)}),
        "nan": TerminationTermCfg(func=mdp.nan_detection, time_out=True),
        "blew_up": TerminationTermCfg(
            func=blew_up,
            params={"max_joint_vel": 200.0, "max_body_vel": 50.0, "max_ball_vel": 100.0},
        ),
    }

    cfg = ManagerBasedRlEnvCfg(
        scene=scene,
        observations=observations,
        actions=actions,
        commands={"kick": ShooterCfg(debug_vis=True)},
        events=events,
        rewards=rewards_cfg,
        terminations=terminations,
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.WORLD,
            lookat=(2.0, 0.0, 0.7),
            distance=6.5,
            elevation=-10.0,
            azimuth=-15.0,
        ),
        # default pyramid friction (robot.py sizes the feet for it), elliptic doubled the step time
        sim=SimulationCfg(njmax=500, mujoco=MujocoCfg(timestep=0.005, iterations=10, ls_iterations=20)),
        decimation=4,  # policy acts every 4 physics steps, 50 Hz
        episode_length_s=4.5,
    )

    # KEEPER_STAGE=3 uv run play ... to watch one stage
    if play and "KEEPER_STAGE" in os.environ:
        cfg.commands["kick"].stage = int(os.environ["KEEPER_STAGE"])
        cfg.commands["kick"].stage_file = ""

    return cfg


def get_ppo_cfg(name: str = "keeper") -> RslRlOnPolicyRunnerCfg:
    # std_range keeps the exploration noise above 0.2, without it some joints collapsed and learning stalled
    gaussian = {
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
        "std_range": (0.2, 100.0),
    }
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(hidden_dims=(512, 256, 128), obs_normalization=True, distribution_cfg=gaussian),
        critic=RslRlModelCfg(hidden_dims=(512, 256, 128), obs_normalization=True),
        algorithm=KeeperPpoCfg(entropy_coef=0.003),  # PPO plus mirroring (mirror.py)
        experiment_name=name,  # runs go to logs/rsl_rl/<name>/
        logger="tensorboard",
        save_interval=50,
        max_iterations=5000,
    )
