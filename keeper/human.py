import math


STRAIGHT_ELBOW = 1.276  # G1 elbow angle (rad) where the shoulder, elbow and wrist line up

# Sources
# CDC: CDC Normal Joint ROM Study (Soucie et al. 2010), adults 20-44
# L&H: Luttgens & Hamilton (1997), the table on WikEM
# M85: Milgrom et al. (1985), 272 young men
# QUT: QUT podiatry guide, eversion is about half of inversion
# WBLT: weight bearing lunge test, a bent knee ankle under 35 deg counts as restricted

# right side joint: (neutral angle in rad, lowest deg, highest deg), left side mirrors these
HUMAN_RANGES = {
    "right_shoulder_pitch_joint": (0.0, -170, 50),  # forward and up 170 (CDC), back 50 (L&H)
    "right_shoulder_roll_joint": (0.0, -180, 50),  # out to the side 180, across the body 50 (L&H)
    "right_shoulder_yaw_joint": (0.0, -90, 90),  # external and internal 90 (L&H)
    "right_elbow_joint": (STRAIGHT_ELBOW, -147, 3),  # bend 147, backwards 3 (CDC)
    "right_wrist_roll_joint": (0.0, -79, 88),  # palm down 79, palm up 88 (CDC)
    "right_wrist_pitch_joint": (0.0, -20, 30),  # toward thumb 20, toward little finger 30 (L&H)
    "right_wrist_yaw_joint": (0.0, -60, 60),  # back of hand 60, toward palm 60 (L&H)
    "waist_yaw_joint": (0.0, -30, 30),  # turn 30 each way (L&H)
    "waist_roll_joint": (0.0, -25, 25),  # side bend 25 each way (L&H)
    "waist_pitch_joint": (0.0, -25, 50),  # lean back 25, bend forward 50 (L&H)
    "right_hip_pitch_joint": (0.0, -132, 18),  # thigh forward 132, back 18 (CDC)
    "right_hip_roll_joint": (0.0, -40, 20),  # leg out 40, across 20 (L&H)
    "right_hip_yaw_joint": (0.0, -50, 40),  # external 50, internal 40 (L&H)
    "right_knee_joint": (0.0, -1, 140),  # backwards 1, bend 140 (CDC)
    "right_ankle_pitch_joint": (0.0, -35, 58),  # toes up 35 with a bent knee (WBLT), toes down 58 (CDC)
    "right_ankle_roll_joint": (0.0, -16, 32),  # sole out 16 (QUT), sole in 32 (M85)
}


def get_limits(joint: str) -> tuple:
    zero, low, high = HUMAN_RANGES[joint.replace("left_", "right_")]
    # left roll and yaw joints turn the other way, pitch joints don't
    if joint.startswith("left_") and ("roll" in joint or "yaw" in joint):
        low, high = -high, -low
    return zero + math.radians(low), zero + math.radians(high)
