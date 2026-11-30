"""What the keeper gets paid for. Each term gives one number per robot per step; task.py sets the weights."""
import torch
from mjlab.envs import mdp

from keeper import human


def kick(env):
    return env.command_manager.get_term("kick")


def stance(env, std, free):
    # a gentle pull toward the set position until the kick: an RMS joint error under `free` rad costs nothing
    k = kick(env)
    robot = k.robot.data
    error = torch.sqrt(torch.mean((robot.joint_pos - robot.default_joint_pos) ** 2, dim=1))
    return torch.exp(-((error - free).clamp(min=0.0) / std) ** 2) * (~k.kicked).float()


def approach(env, std):
    # a palm near the ball's crossing point while the ball is in the air
    k = kick(env)
    return torch.exp(-(k.gap() / std) ** 2) * (k.kicked & (k.true_eta() > 0)).float()


def block(env, std, window, palm=0):
    # a palm on the crossing point at the moment the ball gets there: palm 0 is the nearer one, palm 1 the other,
    # so palm 1 pays only when both hands are there
    k = kick(env)
    return torch.exp(-(k.true_eta() / window) ** 2) * torch.exp(-(k.palm_gaps()[:, palm] / std) ** 2) * k.kicked.float()


def save(env, after):
    # 1 on the step a shot ends without a goal: it bounced back out, or `after` s passed since it arrived
    k = kick(env)
    real = ~env.termination_manager.get_term("blew_up")
    return (k.kicked & ~k.goal() & (k.bounced() | (k.true_eta() < -after)) & real).float()


def hand_save(env, after):
    # the save again, when the ball's first touch was a hand or wrist, by the side of the hand it met:
    # all of it for the palm, half for the edge, none for the back. paid on the save, never for a touch alone
    k = kick(env)
    return save(env, after) * k.touched("hand").float() * (1 + k.facing) / 2


def hold(env, std):
    # every step after the ball's first touch, how well the palms still have it. each palm counts by how close the ball is
    # and how squarely the palm faces it; one palm on it pays half, both the full 1.
    # a deflection is gone within a step, a held (slowed, controlled) ball keeps paying until the shot is decided
    k = kick(env)
    k.feel()
    gap, face = k.palm_contact()
    cup = (torch.exp(-(gap / std) ** 2) * (1 + face) / 2).sort(dim=1, descending=True).values
    return cup[:, 0] * (1 + cup[:, 1]) / 2 * (k.first > 0).float()


def hands_together(env, free):
    # before the kick, metres the palms are closer together than `free`; touching hands are 8 cm apart, the set position 33 cm
    k = kick(env)
    palms = k.robot.data.site_pos_w[:, k.palms]
    return (free - (palms[:, 0] - palms[:, 1]).norm(dim=-1)).clamp(min=0.0) * (~k.kicked).float()


def body_hit(env, part, top_speed):
    # once, on the step the ball's first touch is `part`: (shot speed / top_speed)², the energy the body takes
    k = kick(env)
    hit = k.touched(part) & k.new
    return (torch.norm(k.vel, dim=1) / top_speed) ** 2 * hit.float()


def failed(env):
    t = env.termination_manager
    return (t.get_term("fell") | t.get_term("blew_up")).float()


def action_rate(env, limit):
    # capped, because a blown-up step once gave a 1e9 penalty that wrecked the critic
    return mdp.action_rate_l2(env).clamp(max=limit)


def joint_limits(env, limit):
    return mdp.joint_pos_limits(env).clamp(max=limit)


class upright:
    # every step, how much the chest points up, cos(tilt): 1 straight up, 0.98 in the set position's 12° lean, 0 lying flat

    def __init__(self, cfg, env):
        self.torso = env.scene["robot"].find_bodies("torso_link")[0][0]

    def __call__(self, env):
        q = env.scene["robot"].data.body_link_quat_w[:, self.torso]  # w, x, y, z
        return (1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)).clamp(min=0.0)


class elbows_together:
    # before the kick, metres the elbows are closer together than `free`: the set position has them 32 cm apart,
    # elbows pinned to the ribs (arms hanging straight down) about 25 cm

    def __init__(self, cfg, env):
        self.elbows = env.scene["robot"].find_bodies(("left_elbow_link", "right_elbow_link"), preserve_order=True)[0]

    def __call__(self, env, free):
        e = env.scene["robot"].data.body_link_pos_w[:, self.elbows]
        return (free - (e[:, 0] - e[:, 1]).norm(dim=-1)).clamp(min=0.0) * (~kick(env).kicked).float()


def energy(env):
    # every step, the motors' mechanical power, the sum of |torque × joint speed| in watts: holding still costs nothing,
    # every extra step, hop or swing costs the energy it burns
    d = env.scene["robot"].data
    return (d.qfrc_actuator * d.joint_vel).abs().sum(dim=1)


class human_range:
    # degrees past the average human's range (human.py), summed over all 29 joints.

    def __init__(self, cfg, env):
        robot = env.scene["robot"]
        lo, hi = zip(*(human.limits(name) for name in robot.joint_names))
        self.lo = torch.tensor(lo, device=env.device)
        self.hi = torch.tensor(hi, device=env.device)

    def __call__(self, env, power):
        # each joint's degrees past are raised to `power` before summing: 1 charges every degree the same,
        q = env.scene["robot"].data.joint_pos
        past = (q - self.hi).clamp(min=0.0) + (self.lo - q).clamp(min=0.0)
        return (torch.rad2deg(past) ** power).sum(dim=1)
