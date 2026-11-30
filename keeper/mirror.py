from dataclasses import dataclass, field

import torch
from mjlab.rl import RslRlPpoAlgorithmCfg


# in the pelvis frame (x forward, y left, z up)
VEC = (1, -1, 1)  # positions and velocities, y flips
SPIN = (-1, 1, -1)  # rotations, roll and yaw flip but pitch stays

# how each observation term mirrors, a new term has to be added here or training errors
MIRROR_RULES = {
    "ang_vel": SPIN,
    "gravity": VEC,
    "joint_pos": "joints",
    "joint_vel": "joints",
    "actions": "joints",
    "ball_pos": VEC,
    "ball_vel": VEC,
    "cue": (1,),
    "lin_vel": VEC,
    "privileged": (1, -1, 1, 1, 1, 1, 1),  # crossing point, then timing stuff with no side
}


@dataclass
class SymmetryCfg:
    data_augmentation_func: str = "keeper.mirror:mirror"  # a string so agent.yaml can save it
    use_data_augmentation: bool = True  # train on every batch normal and mirrored
    use_mirror_loss: bool = False
    mirror_loss_coeff: float = 0.0


@dataclass
class KeeperPpoCfg(RslRlPpoAlgorithmCfg):
    # rsl-rl reads symmetry_cfg from the same place as the other PPO settings
    symmetry_cfg: SymmetryCfg = field(default_factory=SymmetryCfg)


def get_joint_twins(names) -> tuple:
    # each joint's twin on the other side and its sign, roll and yaw count the other way
    twins, signs = [], []
    for name in names:
        twin = name.replace("left_", "#").replace("right_", "left_").replace("#", "right_")
        twins.append(names.index(twin))
        signs.append(-1.0 if ("roll" in name or "yaw" in name) else 1.0)
    return twins, signs


def get_tables(env) -> dict:
    # for each obs group and the actions: which column each mirrored number comes from and its sign
    # made once so mirroring a batch is just a gather and a multiply
    base = env.unwrapped
    to_gpu = lambda index, sign: (
        torch.tensor(index, device=base.device),
        torch.tensor(sign, device=base.device),
    )
    joints = get_joint_twins(base.scene["robot"].joint_names)
    tables = {"actions": to_gpu(*get_joint_twins(base.action_manager.get_term("joints").target_names))}

    manager = base.observation_manager
    for group, terms in manager.active_terms.items():
        index, sign, start = [], [], 0
        for term, (size,) in zip(terms, manager.group_obs_term_dim[group]):
            if term not in MIRROR_RULES:
                raise KeyError(f"keeper/mirror.py doesn't know how '{term}' mirrors, add it to MIRROR_RULES")
            rule = MIRROR_RULES[term]
            twins, flips = joints if rule == "joints" else (range(size), rule)
            assert len(twins) == len(flips) == size, f"'{term}' has {size} numbers but its mirror rule doesn't"
            index += [start + i for i in twins]
            sign += [float(s) for s in flips]
            start += size
        tables[group] = to_gpu(index, sign)

    return tables


def mirror(env, obs=None, actions=None) -> tuple:
    # rsl-rl passes a batch and wants [normal; mirrored] back
    # sometimes it only passes obs or only actions, then the other one comes back as None
    if not hasattr(env, "mirror_tables"):
        env.mirror_tables = get_tables(env)
    tables = env.mirror_tables

    if obs is not None:
        flipped = obs.clone()
        for group in obs.keys():
            index, sign = tables[group]
            flipped[group] = obs[group][:, index] * sign
        obs = torch.cat([obs, flipped], dim=0)

    if actions is not None:
        index, sign = tables["actions"]
        actions = torch.cat([actions, actions[:, index] * sign], dim=0)

    return obs, actions
