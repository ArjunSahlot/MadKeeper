import math
from dataclasses import replace

from mjlab.asset_zoo.robots import get_g1_robot_cfg
from mjlab.entity import EntityCfg


LEAN = 0.209  # 12 deg chest lean, tilting the pelvis keeps the feet flat
# mjlab's 0.6 slid 28 cm per shot in test1, a push-off needs about 1, studded boots on grass get 2.7-3
FOOT_FRICTION = 1.4

# knees about 45 deg, weight forward, arms low and in front
SET_POSE = {
    ".*_hip_pitch_joint": -0.56,
    ".*_knee_joint": 0.70,
    ".*_ankle_pitch_joint": -0.35,
    ".*_shoulder_pitch_joint": -0.52,
    ".*_elbow_joint": 0.96,
    "left_shoulder_roll_joint": 0.15,
    "right_shoulder_roll_joint": -0.15,
}


def get_keeper_cfg(stiff: float = 1.0) -> EntityCfg:
    cfg = get_g1_robot_cfg()
    cfg.init_state = EntityCfg.InitialStateCfg(
        pos=(0.3, 0, 0.755),
        rot=(math.cos(LEAN / 2), 0, math.sin(LEAN / 2), 0),
        joint_pos=SET_POSE,
        joint_vel={".*": 0.0},
    )

    feet = r"^(left|right)_foot[1-7]_collision$"
    cfg.collisions = tuple(
        replace(collision, friction={feet: (FOOT_FRICTION,)}) for collision in cfg.collisions
    )

    if stiff != 1.0:
        # same torque limits, damping goes up by sqrt(stiff) so the damping ratio stays the same
        actuators = []
        for actuator in cfg.articulation.actuators:
            actuators.append(
                replace(
                    actuator,
                    stiffness=actuator.stiffness * stiff,
                    damping=actuator.damping * math.sqrt(stiff),
                )
            )
        cfg.articulation = replace(cfg.articulation, actuators=tuple(actuators))

    return cfg
