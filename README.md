# MadKeeper

autonomous goalkeeper in mujoco. unitree g1 learns to save penalties w/ rl (mjlab + rsl-rl ppo)

full writeup: [arjunsahlot.com/writing/madkeeper](https://arjunsahlot.com/writing/madkeeper)

## current idea

- most of the code here doesn't run anything itself. it's rules for a run that `mjlab` executes: scene, what the keeper senses, rewards, when an episode ends
- core files: `task.py`, `shots.py`, `__init__.py`, `robot.py`, `pitch.py`. the rest is mostly reward stuff that's grown pretty messy over training
- "stages" = which subset of shots gets taken at the goal. read from `stage.txt` during training + anything else that needs shot data
  - 1 -> 5: slow shots near the hands -> any speed anywhere on goal
  - 6, 7: hardest shots, on the sides (6 = whole side strips, 7 = top corners)

## commands

```bash
uv run train Keeper --agent.run-name <name>                                                    # checkpoints -> logs/rsl_rl/keeper/<date>_<name>/
uv run tensorboard --logdir logs/rsl_rl                                                        # curves at localhost:6006
uv run play Keeper --viewer viser --checkpoint-file logs/rsl_rl/keeper/<run>/model_<iter>.pt   # sim at localhost:8080
uv run score logs/rsl_rl/keeper/<run>/model_<iter>.pt --stage 5                                # save % on 400 fixed shots
```

## layout

```
keeper/     the mjlab task: scene, shots, rewards, robot
scene/      realism-optimized scene for cool demos
logs/       runs + checkpoints
stage.txt   current stage, re-read live during training
```

## todo

- [ ] strong base now -> think up experiments that tie this to concepts from class
