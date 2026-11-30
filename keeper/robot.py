"""The Unitree G1 with its real motors, starting in a goalkeeper's set position."""
import math
from dataclasses import replace

from mjlab.asset_zoo.robots import get_g1_robot_cfg
from mjlab.entity import EntityCfg

lean = 0.209  # 12° chest lean, made by tilting the pelvis so the feet stay flat
# grip of each foot, sideways push ÷ load before it slides: mjlab's 0.6 made test1 slide 28 cm per shot; a keeper's push-off needs about 1.
# MuJoCo's friction pyramid turns 1.4 into 1.4 along and across the foot and 1.0 at 45°; studded boots on grass reach 2.7-3
foot_friction = 1.4

# knees about 45°, weight forward, arms low and in front
set_pose = {
    ".*_hip_pitch_joint": -0.56, ".*_knee_joint": 0.70, ".*_ankle_pitch_joint": -0.35,
    ".*_shoulder_pitch_joint": -0.52, ".*_elbow_joint": 0.96,
    "left_shoulder_roll_joint": 0.15, "right_shoulder_roll_joint": -0.15,
}


def keeper_cfg(stiff=1.0):
    cfg = get_g1_robot_cfg()
    cfg.init_state = EntityCfg.InitialStateCfg(pos=(0.3, 0, 0.755), rot=(math.cos(lean / 2), 0, math.sin(lean / 2), 0),
                                               joint_pos=set_pose, joint_vel={".*": 0.0})
    cfg.collisions = tuple(replace(c, friction={r"^(left|right)_foot[1-7]_collision$": (foot_friction,)}) for c in cfg.collisions)
    if stiff != 1.0:
        # stiffer springs, same torque limits; damping grows with sqrt(stiff) so each motor's damping ratio stays put
        actuators = tuple(replace(a, stiffness=a.stiffness * stiff, damping=a.damping * math.sqrt(stiff))
                          for a in cfg.articulation.actuators)
        cfg.articulation = replace(cfg.articulation, actuators=actuators)
    return cfg
