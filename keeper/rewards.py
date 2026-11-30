import torch
from mjlab.envs import mdp

from .human import get_limits
from .shots import get_shooter


def stance(env, std: float, free: float) -> torch.Tensor:
    # pull toward the set pose until the kick, an RMS error under `free` rad is free
    shooter = get_shooter(env)
    robot = shooter.robot.data
    error = torch.sqrt(torch.mean((robot.joint_pos - robot.default_joint_pos) ** 2, dim=1))
    return torch.exp(-((error - free).clamp(min=0.0) / std) ** 2) * (~shooter.kicked).float()


def approach(env, std: float) -> torch.Tensor:
    # a palm near the crossing point while the ball is in the air
    shooter = get_shooter(env)
    flying = shooter.kicked & (shooter.get_eta() > 0)
    return torch.exp(-((shooter.get_gap() / std) ** 2)) * flying.float()


def block(env, std: float, window: float, palm: int = 0) -> torch.Tensor:
    # a palm on the crossing point right when the ball gets there
    # palm 0 is the closer one, palm 1 the other one so it only pays when both hands are there
    shooter = get_shooter(env)
    on_time = torch.exp(-((shooter.get_eta() / window) ** 2))
    on_spot = torch.exp(-((shooter.get_palm_gaps()[:, palm] / std) ** 2))
    return on_time * on_spot * shooter.kicked.float()


def save(env, after: float) -> torch.Tensor:
    # 1 on the step a shot ends without a goal: bounced back out, or `after` s since it got there
    shooter = get_shooter(env)
    real = ~env.termination_manager.get_term("blew_up")
    over = shooter.has_bounced() | (shooter.get_eta() < -after)
    return (shooter.kicked & ~shooter.is_goal() & over & real).float()


def hand_save(env, after: float) -> torch.Tensor:
    # the save again if a hand touched first: all of it for the palm, half for the edge, none for the back
    shooter = get_shooter(env)
    return save(env, after) * shooter.is_first_touch("hand").float() * (1 + shooter.facing) / 2


def hold(env, std: float) -> torch.Tensor:
    # after the first touch, how well the palms still have the ball, one palm pays half and both pay 1
    # a deflection is gone in a step, a held ball keeps paying until the shot is over
    shooter = get_shooter(env)
    shooter.update_touches()
    gap, facing = shooter.get_palm_contact()
    cup = (torch.exp(-((gap / std) ** 2)) * (1 + facing) / 2).sort(dim=1, descending=True).values
    return cup[:, 0] * (1 + cup[:, 1]) / 2 * (shooter.first_touch > 0).float()


def hands_together(env, free: float) -> torch.Tensor:
    # before the kick, metres the palms are closer than `free` (touching hands are 8 cm, the set pose 33 cm)
    shooter = get_shooter(env)
    palms = shooter.robot.data.site_pos_w[:, shooter.palms]
    return (free - (palms[:, 0] - palms[:, 1]).norm(dim=-1)).clamp(min=0.0) * (~shooter.kicked).float()


def body_hit(env, part: str, top_speed: float) -> torch.Tensor:
    # once, when the ball's first touch is `part`: (speed / top_speed)^2, the energy the body takes
    shooter = get_shooter(env)
    hit = shooter.is_first_touch(part) & shooter.new_touch
    return (torch.norm(shooter.vel, dim=1) / top_speed) ** 2 * hit.float()


def fell(env) -> torch.Tensor:
    terms = env.termination_manager
    return (terms.get_term("fell") | terms.get_term("blew_up")).float()


def action_rate(env, limit: float) -> torch.Tensor:
    # capped because a blown up step once gave a 1e9 penalty that wrecked the critic
    return mdp.action_rate_l2(env).clamp(max=limit)


def joint_limits(env, limit: float) -> torch.Tensor:
    return mdp.joint_pos_limits(env).clamp(max=limit)


class Upright:
    # cos(chest tilt): 1 straight up, 0.98 in the set pose, 0 lying down

    def __init__(self, cfg, env) -> None:
        self.torso = env.scene["robot"].find_bodies("torso_link")[0][0]

    def __call__(self, env) -> torch.Tensor:
        quat = env.scene["robot"].data.body_link_quat_w[:, self.torso]  # w, x, y, z
        return (1 - 2 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)).clamp(min=0.0)


class ElbowsTogether:
    # before the kick, metres the elbows are closer than `free` (set pose 32 cm, pinned to the ribs 25 cm)

    def __init__(self, cfg, env) -> None:
        names = ("left_elbow_link", "right_elbow_link")
        self.elbows = env.scene["robot"].find_bodies(names, preserve_order=True)[0]

    def __call__(self, env, free: float) -> torch.Tensor:
        elbows = env.scene["robot"].data.body_link_pos_w[:, self.elbows]
        apart = (elbows[:, 0] - elbows[:, 1]).norm(dim=-1)
        return (free - apart).clamp(min=0.0) * (~get_shooter(env).kicked).float()


def energy(env) -> torch.Tensor:
    # the motors' power in watts, sum of |torque * joint speed|
    data = env.scene["robot"].data
    return (data.qfrc_actuator * data.joint_vel).abs().sum(dim=1)


class HumanRange:
    # degrees past an average human's range (human.py), summed over all 29 joints

    def __init__(self, cfg, env) -> None:
        robot = env.scene["robot"]
        lows, highs = zip(*(get_limits(name) for name in robot.joint_names))
        self.low = torch.tensor(lows, device=env.device)
        self.high = torch.tensor(highs, device=env.device)

    def __call__(self, env, power: float) -> torch.Tensor:
        # each joint's degrees past get raised to `power` first, 1 charges every degree the same
        q = env.scene["robot"].data.joint_pos
        past = (q - self.high).clamp(min=0.0) + (self.low - q).clamp(min=0.0)
        return (torch.rad2deg(past) ** power).sum(dim=1)
