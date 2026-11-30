"""Left-right mirror of the keeper's observations and actions, for rsl-rl's Symmetry extension.

PPO trains on every batch twice, as recorded and mirrored, so a save learned on one side is learned on the other.
The mirror plane is the robot's own front-to-back plane: in the pelvis frame (x forward, y left, z up),
sideways numbers flip, and left and right joints swap.
"""
from dataclasses import dataclass, field

import torch
from mjlab.rl import RslRlPpoAlgorithmCfg

VEC = (1, -1, 1)  # positions, velocities and directions: y flips
SPIN = (-1, 1, -1)  # rotation axes: a roll or turn to the left becomes one to the right, pitch stays

# how each observation term mirrors. A new term needs a line here, or training stops with an error
HOW = {
    "ang_vel": SPIN, "gravity": VEC, "joint_pos": "joints", "joint_vel": "joints", "actions": "joints",
    "ball_pos": VEC, "ball_vel": VEC, "cue": (1,), "lin_vel": VEC,
    "privileged": (1, -1, 1, 1, 1, 1, 1),  # crossing point xyz, then timing numbers with no side
}


@dataclass
class SymmetryCfg:
    # rsl-rl's settings for rsl_rl/extensions/symmetry.py; the function is named as text so agent.yaml records it
    data_augmentation_func: str = "keeper.mirror:mirror"
    use_data_augmentation: bool = True  # train on every batch twice: as recorded and mirrored
    use_mirror_loss: bool = False  # or: penalize left and right answers that disagree, without the mirrored data
    mirror_loss_coeff: float = 0.0


@dataclass
class KeeperPpoCfg(RslRlPpoAlgorithmCfg):
    # mjlab's PPO settings plus symmetry_cfg, which rsl-rl reads from the same place.
    # With both switches off, rsl-rl still logs Loss/symmetry: a measure of how lopsided the policy is
    symmetry_cfg: SymmetryCfg = field(default_factory=SymmetryCfg)


def joint_twins(names):
    # each joint's mirror twin, and its sign: roll and yaw joints count the other way on the other side
    twin = [names.index(n.replace("left_", "#").replace("right_", "left_").replace("#", "right_")) for n in names]
    sign = [-1.0 if ("roll" in n or "yaw" in n) else 1.0 for n in names]
    return twin, sign


def tables(env):
    # per observation group and for the actions: which column each mirrored number comes from, and its sign.
    # Built once, so mirroring a batch is one gather and one multiply on the GPU
    base = env.unwrapped
    gpu = lambda index, sign: (torch.tensor(index, device=base.device), torch.tensor(sign, device=base.device))
    joints = joint_twins(base.scene["robot"].joint_names)
    out = {"actions": gpu(*joint_twins(base.action_manager.get_term("joints").target_names))}
    manager = base.observation_manager
    for group, terms in manager.active_terms.items():
        index, sign, start = [], [], 0
        for term, (size,) in zip(terms, manager.group_obs_term_dim[group]):
            if term not in HOW:
                raise KeyError(f"keeper/mirror.py doesn't know how observation '{term}' mirrors: add it to HOW")
            twin, flip = joints if HOW[term] == "joints" else (range(size), HOW[term])
            assert len(twin) == len(flip) == size, f"observation '{term}' has {size} numbers, its mirror rule doesn't"
            index += [start + i for i in twin]
            sign += [float(s) for s in flip]
            start += size
        out[group] = gpu(index, sign)
    return out


def mirror(env, obs=None, actions=None):
    # rsl-rl calls this with a mini-batch and gets back [original; mirrored], twice the rows.
    # It sometimes passes only obs or only actions; the missing one comes back as None
    if not hasattr(env, "_mirror"):
        env._mirror = tables(env)
    t = env._mirror
    if obs is not None:
        flipped = obs.clone()
        for group in obs.keys():
            index, sign = t[group]
            flipped[group] = obs[group][:, index] * sign
        obs = torch.cat([obs, flipped], dim=0)
    if actions is not None:
        index, sign = t["actions"]
        actions = torch.cat([actions, actions[:, index] * sign], dim=0)
    return obs, actions
