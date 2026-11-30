"""How far an average adult can move each joint, written as limits on the G1's own joints.

rewards.human_range charges for every degree a joint goes past these. Sources:
  CDC   the CDC Normal Joint ROM Study (Soucie et al., Haemophilia 2010), measured adults 20-44
  L&H   Luttgens & Hamilton (1997), the textbook table on WikEM
  M85   Milgrom et al., Foot & Ankle 1985, 272 young men
  QUT   QUT podiatry guide: eversion is about half of inversion (approximate)
  WBLT  the weight-bearing lunge test: clinical studies call a bent-knee ankle restricted at 35° or less
"""
import math

STRAIGHT_ELBOW = 1.276  # the G1 elbow angle (rad) where shoulder, elbow and wrist line up

# right-side joint: (angle of anatomical neutral in rad, lowest and highest human angle in degrees from it,
# measured in the joint's own direction). The left side mirrors these (see limits).
HUMAN = {
    "right_shoulder_pitch_joint": (0.0, -170, 50),        # arm forward and up 170 (CDC), arm back 50 (L&H)
    "right_shoulder_roll_joint": (0.0, -180, 50),         # arm out to the side 180, across the body 50 (L&H)
    "right_shoulder_yaw_joint": (0.0, -90, 90),           # external and internal rotation 90 each (L&H)
    "right_elbow_joint": (STRAIGHT_ELBOW, -147, 3),       # bend 147, bend backwards 3 (CDC)
    "right_wrist_roll_joint": (0.0, -79, 88),             # palm down 79, palm up 88 (CDC)
    "right_wrist_pitch_joint": (0.0, -20, 30),            # toward the thumb 20, toward the little finger 30 (L&H)
    "right_wrist_yaw_joint": (0.0, -60, 60),              # back of the hand 60, toward the palm 60 (L&H)
    "waist_yaw_joint": (0.0, -30, 30),                    # turn right 30, turn left 30 (L&H)
    "waist_roll_joint": (0.0, -25, 25),                   # side bend left 25, right 25 (L&H)
    "waist_pitch_joint": (0.0, -25, 50),                  # lean back 25, bend forward 50 (L&H)
    "right_hip_pitch_joint": (0.0, -132, 18),             # thigh forward 132, thigh back 18 (CDC)
    "right_hip_roll_joint": (0.0, -40, 20),               # leg out to the side 40, across 20 (L&H)
    "right_hip_yaw_joint": (0.0, -50, 40),                # external rotation 50, internal 40 (L&H)
    "right_knee_joint": (0.0, -1, 140),                   # bend backwards 1, bend 140 (CDC)
    "right_ankle_pitch_joint": (0.0, -35, 58),            # toes up 35 with the knee bent (WBLT), toes down 58 (CDC)
    "right_ankle_roll_joint": (0.0, -16, 32),             # sole out 16 (QUT), sole in 32 (M85)
}


def limits(joint):
    """(lowest, highest) human angle of one G1 joint, in the joint's radians.

    Left joints that turn about x or z (roll, yaw) mirror with a sign flip; pitch joints turn about y and don't.
    """
    zero, lo, hi = HUMAN[joint.replace("left_", "right_")]
    if joint.startswith("left_") and ("roll" in joint or "yaw" in joint):
        lo, hi = -hi, -lo
    return zero + math.radians(lo), zero + math.radians(hi)
