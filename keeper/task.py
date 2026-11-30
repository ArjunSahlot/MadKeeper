"""The task mjlab trains: the scene, what the keeper senses, its rewards, when episodes end, and PPO's settings."""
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

from keeper import rewards
from keeper.mirror import KeeperPpoCfg
from keeper.pitch import add_goal, ball_spec
from keeper.rewards import kick
from keeper.robot import keeper_cfg
from keeper.shots import KickCfg, palm_sensor, touch_sensor


# senses beyond the robot's own body: the exact ball, seen from the pelvis
def ball_pos(env):
    k = kick(env)
    return k.relative(k.ball.data.root_link_pos_w - k.origins())


def ball_vel(env):
    k = kick(env)
    return quat_apply_inverse(k.robot.data.root_link_quat_w, k.ball.data.root_link_lin_vel_w)


def privileged(env):
    # critic only: the true crossing point and timing, which the actor has to work out itself
    k = kick(env)
    on = k.kicked.float()[:, None]
    return torch.cat([k.relative(k.target) * on, k.true_eta().clamp(-0.3, 3.0)[:, None] * on, on, (k.wait - k.now()).clamp(-0.3, 3.0)[:, None], k.cue_error[:, None]], dim=1)


# episode endings
def over(env, after):
    # the shot is decided: a goal, a bounce back out, or `after` s since the ball arrived
    k = kick(env)
    k.feel()  # what the ball touched, recorded every step even if no reward asks for it
    goal = k.goal()
    done = k.kicked & (goal | k.bounced() | (k.true_eta() < -after))
    k.metrics["saved"][:] = torch.where(done, (~goal).float(), k.metrics["saved"])  # recorded before the reset wipes it
    return done


def fell_waiting(env, limit_angle):
    # tipping past limit_angle ends the episode only before the kick; diving to the ground is allowed
    return mdp.bad_orientation(env, limit_angle) & ~kick(env).kicked


def blew_up(env, max_joint_vel, max_body_vel, max_ball_vel):
    # physics that diverged but is still finite (nan_detection only catches NaN): stop before it reaches the normalizer
    k = kick(env)
    robot, ball = k.robot.data, k.ball.data
    bad = (robot.joint_vel.abs() > max_joint_vel).any(dim=1)
    bad |= (robot.root_link_lin_vel_w.abs() > max_body_vel).any(dim=1)
    bad |= (robot.root_link_ang_vel_w.abs() > max_joint_vel).any(dim=1)
    bad |= (ball.root_link_lin_vel_w.abs() > max_ball_vel).any(dim=1)
    return bad


def env_cfg(stiff=1.0, play=False):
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
    critic = {**actor, "lin_vel": ObservationTermCfg(func=mdp.base_lin_vel), "privileged": ObservationTermCfg(func=privileged)}
    for term in critic.values():  # the actor shares these term objects, so it is clipped too
        term.clip = (-100.0, 100.0)

    cfg = ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            terrain=TerrainEntityCfg(terrain_type="plane"),
            entities={"robot": keeper_cfg(stiff), "ball": EntityCfg(spec_fn=ball_spec)},
            env_spacing=6.0,
            spec_fn=add_goal,
            sensors=(touch_sensor(), palm_sensor()),
        ),
        observations={
            # the actor's senses get noise in training, never in play
            "actor": ObservationGroupCfg(actor, enable_corruption=not play, nan_policy="warn", nan_check_per_term=True),
            "critic": ObservationGroupCfg(critic, nan_policy="warn", nan_check_per_term=True),
        },
        actions={
            # radians per unit of action stay the real-G1 values when `stiff` changes, so both motor runs get the same reach
            "joints": JointPositionActionCfg(entity_name="robot", actuator_names=(".*",), scale=G1_ACTION_SCALE),
        },
        commands={"kick": KickCfg(debug_vis=True)},
        events={
            "reset_base": EventTermCfg(func=mdp.reset_root_state_uniform, mode="reset",
                                       params={"pose_range": {}, "velocity_range": {}}),
            "reset_joints": EventTermCfg(func=mdp.reset_joints_by_offset, mode="reset",
                                         params={"position_range": (-0.05, 0.05), "velocity_range": (0.0, 0.0),
                                                 "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))}),
        },
        rewards={  # mjlab multiplies every term by weight × dt (0.02 s)
            "stance": RewardTermCfg(func=rewards.stance, weight=4.0, params={"std": 0.4, "free": 0.05}),
            "approach": RewardTermCfg(func=rewards.approach, weight=2.0, params={"std": 0.5}),
            "block": RewardTermCfg(func=rewards.block, weight=20.0, params={"std": 0.3, "window": 0.2}),
            "block_fine": RewardTermCfg(func=rewards.block, weight=20.0, params={"std": 0.08, "window": 0.1}),
            # the other hand there too, a quarter of block: std stays wide because two palms can't both sit on the ball's center
            "both_hands": RewardTermCfg(func=rewards.block, weight=5.0, params={"std": 0.3, "window": 0.2, "palm": 1}),
            "save": RewardTermCfg(func=rewards.save, weight=500.0, params={"after": 0.6}),  # +10 per save
            # +5 more if a hand touched first with its palm, +2.5 with its edge, 0 with its back
            "hand_save": RewardTermCfg(func=rewards.hand_save, weight=250.0, params={"after": 0.6}),
            # up to +6 for both palms on the ball the whole 0.6 s after it arrives, +3 for one; a deflection earns about 0.05
            "hold": RewardTermCfg(func=rewards.hold, weight=10.0, params={"std": 0.08}),
            # a 27 m/s ball costs 6 on the head, 2 on the torso, less by speed²; both stay under a save, so blocking still beats a goal
            "head_hit": RewardTermCfg(func=rewards.body_hit, weight=-300.0, params={"part": "head", "top_speed": 27.0}),
            "torso_hit": RewardTermCfg(func=rewards.body_hit, weight=-100.0, params={"part": "torso", "top_speed": 27.0}),
            # up to +1 per second of standing tall, all episode; a dive gives up only the last fraction of a second, a few tenths
            "upright": RewardTermCfg(func=rewards.upright, weight=1.0),
            # before the kick, -1.5 per second per 10 cm the palms are closer than 25 cm: test4's touching hands cost about 4 a shot
            "hands_together": RewardTermCfg(func=rewards.hands_together, weight=-15.0, params={"free": 0.25}),
            # before the kick, -0.5 per second per cm the elbows are closer than 30 cm: test5's elbows-pinned stance (25 cm) costs 2.5 a second
            "elbows_together": RewardTermCfg(func=rewards.elbows_together, weight=-50.0, params={"free": 0.30}),
            # -1 per kilojoule the motors put out, all episode
            "energy": RewardTermCfg(func=rewards.energy, weight=-0.001),
            "action_rate": RewardTermCfg(func=rewards.action_rate, weight=-0.005, params={"limit": 2000.0}),
            "joint_limits": RewardTermCfg(func=rewards.joint_limits, weight=-1.0, params={"limit": 20.0}),
            # -0.002 per degree past a human's range per step, double test3's -0.05: about 1.2 per shot for test3-quad's model_9999
            "human_range": RewardTermCfg(func=rewards.human_range, weight=-0.1, params={"power": 1.0}),
            "fell": RewardTermCfg(func=rewards.failed, weight=-200.0),  # -4 per fall
        },
        terminations={
            "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
            "over": TerminationTermCfg(func=over, params={"after": 0.6}),
            "fell": TerminationTermCfg(func=fell_waiting, params={"limit_angle": math.radians(60)}),
            "nan": TerminationTermCfg(func=mdp.nan_detection, time_out=True),
            "blew_up": TerminationTermCfg(func=blew_up, params={"max_joint_vel": 200.0, "max_body_vel": 50.0,
                                                                "max_ball_vel": 100.0}),
        },
        viewer=ViewerConfig(origin_type=ViewerConfig.OriginType.WORLD, lookat=(2.0, 0.0, 0.7),
                            distance=6.5, elevation=-10.0, azimuth=-15.0),
        # friction stays MuJoCo's default pyramid (robot.py sizes the feet for it): cone="elliptic" doubled the step time
        sim=SimulationCfg(njmax=500, mujoco=MujocoCfg(timestep=0.005, iterations=10, ls_iterations=20)),
        decimation=4,  # the policy acts every 4 physics steps: 50 Hz
        episode_length_s=4.5,
    )
    if play and "KEEPER_STAGE" in os.environ:  # KEEPER_STAGE=3 uv run play ... watches one stage
        cfg.commands["kick"].stage = int(os.environ["KEEPER_STAGE"])
        cfg.commands["kick"].stage_file = ""
    return cfg


def ppo_cfg(name="keeper"):
    # std_range floors the exploration noise at 0.2: without it, some joints' noise collapsed and stalled learning
    gaussian = {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar", "std_range": (0.2, 100.0)}
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(hidden_dims=(512, 256, 128), obs_normalization=True, distribution_cfg=gaussian),
        critic=RslRlModelCfg(hidden_dims=(512, 256, 128), obs_normalization=True),
        algorithm=KeeperPpoCfg(entropy_coef=0.003),  # PPO plus left-right mirroring (mirror.py)
        experiment_name=name,  # runs go to logs/rsl_rl/<name>/
        logger="tensorboard",
        save_interval=50,
        max_iterations=5000,
    )
