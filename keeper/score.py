import argparse
import json
import math
from dataclasses import asdict

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from tqdm import trange

import keeper  # noqa: F401, registers the tasks


OUTCOMES = ("running", "saved", "goal", "fell", "timeout")


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    # 95% range for a rate of k out of n
    p = k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return mid - half, mid + half


def get_shots(shooter_cfg, stage: int, n: int, seed: int, device: str) -> tuple:
    # one shot per robot, drawn on the cpu from its own seed so it's the same every time
    gen = torch.Generator().manual_seed(seed)
    uniform = lambda low, high: (torch.rand(n, generator=gen) * (high - low) + low).to(device)
    (slow, fast), (inner, outer), (low, high) = shooter_cfg.stages[stage - 1]
    side = torch.where(torch.rand(n, generator=gen) < 0.5, -1.0, 1.0).to(device)
    speed = uniform(slow, fast)
    y = side * uniform(inner, outer)
    z = uniform(low, high)
    wait = uniform(*shooter_cfg.wait)
    cue_error = uniform(-1, 1) * shooter_cfg.cue_error
    return speed, y, z, wait, cue_error


def main():
    parser = argparse.ArgumentParser(description="Score a checkpoint on fixed shots.")
    parser.add_argument("checkpoint", help="a model_N.pt file, or 'zero'")
    parser.add_argument("--task", default="Keeper")
    parser.add_argument("--stage", type=int, default=1)
    parser.add_argument("--shots", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", help="save every shot to this json file")
    args = parser.parse_args()
    device, n = "cuda:0", args.shots

    print("-" * 50)
    print("Scoring checkpoint:")
    print(f"  Checkpoint: {args.checkpoint}")
    print(f"  Task: {args.task}")
    print(f"  Stage: {args.stage}")
    print(f"  Shots: {n} (seed {args.seed})\n")

    torch.manual_seed(args.seed)  # the joint offsets at reset are part of the test too
    cfg = load_env_cfg(args.task, play=True)
    cfg.seed, cfg.scene.num_envs = args.seed, n
    shooter_cfg = cfg.commands["kick"]
    shooter_cfg.stage, shooter_cfg.stage_file = args.stage, ""  # never follow the live stage file
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    wrapped = RslRlVecEnvWrapper(env)

    if args.checkpoint == "zero":
        policy = lambda obs: torch.zeros(n, env.action_manager.total_action_dim, device=device)
    else:
        runner = MjlabOnPolicyRunner(wrapped, asdict(load_rl_cfg(args.task)), device=device)
        runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True, map_location=device)
        policy = runner.get_inference_policy(device=device)

    speed, y, z, wait, cue_error = get_shots(shooter_cfg, args.stage, n, args.seed, device)
    shooter = env.command_manager.get_term("kick")
    shooter.aim(torch.arange(n, device=device), speed, y, z, wait, cue_error)

    save_col = env.reward_manager.active_terms.index("save")
    outcome = torch.zeros(n, dtype=torch.long, device=device)  # index into OUTCOMES
    miss = torch.full((n,), 2.0, device=device)
    obs = wrapped.get_observations()
    steps = int(cfg.episode_length_s / env.step_dt) + 5
    with torch.no_grad():
        for _ in trange(steps, desc="Shooting", unit="steps"):
            obs, _, dones, _ = wrapped.step(policy(obs))
            live = outcome == 0
            ended = live & dones.bool()
            terms = env.termination_manager
            saved = env.reward_manager._step_reward[:, save_col] > 0
            fell = terms.get_term("fell") | terms.get_term("blew_up")
            result = torch.where(saved, 1, torch.where(fell, 3, torch.where(terms.get_term("time_out"), 4, 2)))
            outcome = torch.where(ended, result, outcome)
            miss = torch.where(live & ~dones.bool(), shooter.metrics["miss"], miss)
            if (outcome > 0).all():
                break

    outcome, speed, side_dist, z = outcome.cpu(), speed.cpu(), y.abs().cpu(), z.cpu()
    saves = int((outcome == 1).sum())
    range_low, range_high = wilson(saves, n)
    get_pct = lambda mask: f"{(outcome[mask] == 1).float().mean().item():.1%}"

    print(f"\nSaved {saves} of {n} = {saves / n:.1%} (95% range {range_low:.1%} to {range_high:.1%})")
    print(f"Goals: {int((outcome == 2).sum())}, fell before the kick: {int((outcome == 3).sum())}\n")

    (slow, fast), (inner, outer), (low, high) = shooter_cfg.stages[args.stage - 1]
    y_mid, z_mid = (inner + outer) / 2, (low + high) / 2
    print("By zone       inner         outer")
    for name, height in (("high", z >= z_mid), ("low ", z < z_mid)):
        cells = [height & (side_dist < y_mid), height & (side_dist >= y_mid)]
        print(f"  {name}  " + "".join(f"{get_pct(m):>8} of {int(m.sum()):3d}" for m in cells))

    edges = torch.linspace(slow, fast, 4)
    speeds = []
    for i in range(3):
        mask = (speed >= edges[i]) & (speed <= edges[i + 1])
        speeds.append(f"{edges[i]:.0f}-{edges[i + 1]:.0f} m/s {get_pct(mask)}")
    print("By speed  " + ",  ".join(speeds))

    if args.out:
        rows = []
        for i in range(n):
            rows.append(
                {
                    "speed": round(float(speed[i]), 2),
                    "y": round(float(y[i]), 3),
                    "z": round(float(z[i]), 3),
                    "outcome": OUTCOMES[int(outcome[i])],
                    "miss": round(float(miss[i]), 3),
                }
            )
        data = {
            "task": args.task,
            "checkpoint": args.checkpoint,
            "stage": args.stage,
            "seed": args.seed,
            "shots": n,
            "saved": saves,
            "low": range_low,
            "high": range_high,
            "rows": rows,
        }
        with open(args.out, "w") as f:
            json.dump(data, f)
        print(f"\nSaved every shot to {args.out}")

    print("-" * 50)


if __name__ == "__main__":
    main()
