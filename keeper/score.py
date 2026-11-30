"""Score a checkpoint on fixed shots: the same shots every time, so checkpoints compare fairly.

  uv run score logs/rsl_rl/keeper/<run>/model_1000.pt --stage 1
  uv run score zero --stage 1          (no policy: the robot just holds its set position)
"""
import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

import keeper  # noqa: F401  registers the tasks

OUTCOMES = ("running", "saved", "goal", "fell", "timeout")


def wilson(k, n, z=1.96):
    # 95% range for a rate measured as k out of n
    p = k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return mid - half, mid + half


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", help="a model_N.pt file, or 'zero'")
    ap.add_argument("--task", default="Keeper")
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--shots", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="save every shot to this json file")
    a = ap.parse_args()
    dev, n = "cuda:0", a.shots

    torch.manual_seed(a.seed)  # the small joint offsets at reset are part of the test too
    cfg = load_env_cfg(a.task, play=True)
    cfg.seed, cfg.scene.num_envs = a.seed, n
    kick_cfg = cfg.commands["kick"]
    kick_cfg.stage, kick_cfg.stage_file = a.stage, ""  # a test never follows the live stage file
    env = ManagerBasedRlEnv(cfg=cfg, device=dev)
    wrapped = RslRlVecEnvWrapper(env)
    if a.checkpoint == "zero":
        policy = lambda obs: torch.zeros(n, env.action_manager.total_action_dim, device=dev)
    else:
        runner = MjlabOnPolicyRunner(wrapped, asdict(load_rl_cfg(a.task)), device=dev)
        runner.load(a.checkpoint, load_cfg={"actor": True}, strict=True, map_location=dev)
        policy = runner.get_inference_policy(device=dev)

    # one shot per robot, drawn on the CPU from its own seed
    gen = torch.Generator().manual_seed(a.seed)
    u = lambda lo, hi: (torch.rand(n, generator=gen) * (hi - lo) + lo).to(dev)
    (slow, fast), (inner, outer), (low, high) = kick_cfg.stages[a.stage - 1]
    side = torch.where(torch.rand(n, generator=gen) < 0.5, -1.0, 1.0).to(dev)
    speed = u(slow, fast)
    y, z = side * u(inner, outer), u(low, high)
    wait, err = u(*kick_cfg.wait), u(-1, 1) * kick_cfg.cue_error
    k = env.command_manager.get_term("kick")
    k.aim(torch.arange(n, device=dev), speed, y, z, wait, err)

    save_col = env.reward_manager.active_terms.index("save")
    outcome = torch.zeros(n, dtype=torch.long, device=dev)  # index into OUTCOMES
    miss = torch.full((n,), 2.0, device=dev)
    obs = wrapped.get_observations()
    with torch.no_grad():
        for _ in range(int(cfg.episode_length_s / env.step_dt) + 5):
            obs, _, dones, _ = wrapped.step(policy(obs))
            live, ended = outcome == 0, (outcome == 0) & dones.bool()
            terms = env.termination_manager
            saved = env.reward_manager._step_reward[:, save_col] > 0
            fell = terms.get_term("fell") | terms.get_term("blew_up")
            result = torch.where(saved, 1, torch.where(fell, 3, torch.where(terms.get_term("time_out"), 4, 2)))
            outcome = torch.where(ended, result, outcome)
            miss = torch.where(live & ~dones.bool(), k.metrics["miss"], miss)
            if (outcome > 0).all():
                break

    o, sp, ay, zz = outcome.cpu(), speed.cpu(), y.abs().cpu(), z.cpu()
    saves = int((o == 1).sum())
    lo, hi = wilson(saves, n)
    print(f"{a.task} stage {a.stage}, {n} shots (seed {a.seed}): saved {saves} = {saves / n:.1%} "
          f"(95% range {lo:.1%} to {hi:.1%}), goals {int((o == 2).sum())}, fell before the kick {int((o == 3).sum())}")
    pct = lambda m: f"{(o[m] == 1).float().mean().item():.1%}"
    ymid, zmid = (inner + outer) / 2, (low + high) / 2
    print("by zone       inner         outer")
    for name, zsel in (("high", zz >= zmid), ("low ", zz < zmid)):
        cells = [zsel & (ay < ymid), zsel & (ay >= ymid)]
        print(f"  {name}  " + "".join(f"{pct(m):>8} of {int(m.sum()):3d}" for m in cells))
    edges = torch.linspace(slow, fast, 4)
    print("by speed  " + ",  ".join(f"{edges[i]:.0f}-{edges[i + 1]:.0f} m/s {pct((sp >= edges[i]) & (sp <= edges[i + 1]))}"
                                    for i in range(3)))
    if a.out:
        rows = [dict(speed=round(float(sp[i]), 2), y=round(float(y[i]), 3), z=round(float(zz[i]), 3),
                     outcome=OUTCOMES[int(o[i])], miss=round(float(miss[i]), 3)) for i in range(n)]
        Path(a.out).write_text(json.dumps(dict(task=a.task, checkpoint=a.checkpoint, stage=a.stage, seed=a.seed,
                                               shots=n, saved=saves, low=lo, high=hi, rows=rows)))
        print("wrote", a.out)


if __name__ == "__main__":
    main()
