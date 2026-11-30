"""The penalty taker: when the kick comes, where it goes, how fast, and the run-up the keeper reads."""
import re
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

from keeper.pitch import half_width, height, keeper_x, radius, spot_x

g = 9.81

# (speed m/s, distance from the goal's center m, height m), each as (low, high)
STAGES = (
    ((8.0, 11.0), (0.5, 1.1), (0.3, 1.2)),
    ((8.0, 14.0), (0.4, 1.6), (0.15, 1.4)),
    ((10.0, 18.0), (0.3, 2.1), (0.15, 1.6)),
    ((10.0, 22.0), (0.0, 2.45), (0.1, 1.65)),
    ((6.0, 27.0), (0.0, 2.5), (0.1, 1.65)),
    ((6.0, 27.0), (1.8, 2.5), (0.1, 1.65)),  # 6: the strips by both posts, top to bottom
    ((6.0, 27.0), (1.8, 2.5), (1.2, 1.65)),  # 7: the top corners
)
STAGE_FILE = Path(__file__).resolve().parent.parent / "stage.txt"

# the robot's collision shapes in groups, matched by name; if two groups are hit in the same 5 ms physics step, the later one counts
PARTS = {"hand": "hand|wrist", "arm": "elbow|shoulder", "leg": "hip|thigh|shin|linkage|foot", "torso": "torso|pelvis", "head": "head"}


def touch_sensor():
    # the force between the ball and each of the robot's 33 collision shapes, kept for all 4 physics steps of a policy step
    return ContactSensorCfg(name="ball_touch", primary=ContactMatch(mode="geom", pattern=".*_collision", entity="robot"),
                            secondary=ContactMatch(mode="geom", pattern="ball", entity="ball"), fields=("force",), history_length=4)


# palms face each other in the G1's zero pose: the left one along its hand's -y, the right one along +y
palm_axis = ((0.0, -1.0, 0.0), (0.0, 1.0, 0.0))
palm_reach = radius + 0.035  # ball centre to palm site when the ball touches the hand (the hand is a 3.5 cm capsule)


def palm_sensor():
    # the two hands only, with the push's direction in world axes: which side of the hand the ball met
    return ContactSensorCfg(name="palm_touch", primary=ContactMatch(mode="geom", pattern=r"(left|right)_hand_collision", entity="robot"),
                            secondary=ContactMatch(mode="geom", pattern="ball", entity="ball"), fields=("force", "normal", "tangent"),
                            global_frame=True, history_length=4)


class Kick(CommandTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.robot, self.ball = env.scene["robot"], env.scene["ball"]
        self.palms, _ = self.robot.find_sites(("left_palm", "right_palm"), preserve_order=True)
        n, dev = self.num_envs, self.device
        zeros = lambda *shape: torch.zeros(n, *shape, device=dev)
        self.wait, self.cue_error, self.kick_time, self.cross_time = zeros(), zeros(), zeros(), zeros()
        self.start, self.vel, self.target = zeros(3), zeros(3), zeros(3)
        self.kicked = torch.zeros(n, dtype=torch.bool, device=dev)
        self.scored = torch.zeros_like(self.kicked)
        self.rest = torch.tensor([spot_x, 0.0, radius], device=dev)
        self.read_at = -9.0
        self.sensor = env.scene["ball_touch"]
        self.part = torch.tensor([next(i for i, p in enumerate(PARTS.values(), 1) if re.search(p, name)) for name in self.sensor.primary_names], device=dev)
        self.first = torch.zeros(n, dtype=torch.long, device=dev)  # the group the ball touched first, 1-5 in PARTS order, 0 = nothing yet
        self.new = torch.zeros_like(self.kicked)  # that first touch happened this step
        self.felt_at = -1
        self.palm_touch = env.scene["palm_touch"]
        self.palm_side = torch.tensor([0 if "left" in name else 1 for name in self.palm_touch.primary_names], device=dev)
        self.palm_axis = torch.tensor(palm_axis, device=dev)
        self.facing = zeros()  # how squarely the first hand to touch the ball met it: 1 palm, 0 side of the hand, -1 back
        self.palmed = torch.zeros_like(self.kicked)  # a hand has touched the ball, so `facing` is set
        for name in ("saved", "miss", "stage", "speed", *(f"touch_{p}" for p in PARTS), "touch_palm", "touch_back"):  # logged as Metrics/kick/<name> when an episode ends
            self.metrics[name] = zeros()

    def now(self):
        return self._env.episode_length_buf.float() * self._env.step_dt

    def origins(self):
        return self._env.scene.env_origins

    def relative(self, point):
        # a point on this robot's pitch, seen from its pelvis
        robot = self.robot.data
        return quat_apply_inverse(robot.root_link_quat_w, point + self.origins() - robot.root_link_pos_w)

    def true_eta(self):
        # seconds until the ball reaches the keeper's plane (9 before the kick)
        return torch.where(self.kicked, self.kick_time + self.cross_time - self.now(), torch.full_like(self.wait, 9.0))

    def cue(self):
        # the run-up as a rough clock: 1 before it starts, 0 around the strike, off by up to cue_error s
        return ((self.wait + self.cue_error - self.now()) / self.cfg.runup).clamp(0.0, 1.0)

    def palm_gaps(self):
        # each palm's distance to where the ball crosses the keeper's plane, nearer palm first
        palms = self.robot.data.site_pos_w[:, self.palms] - self.origins()[:, None]
        return torch.norm(palms - self.target[:, None], dim=-1).sort(dim=1).values

    def gap(self):
        # nearest palm to where the ball crosses the keeper's plane
        return self.palm_gaps()[:, 0]

    def palm_normals(self):
        # the way each palm (left, right) faces, in world axes
        q = self.robot.data.site_quat_w[:, self.palms]
        return quat_apply(q, self.palm_axis.expand(q.shape[0], 2, 3))

    def palm_contact(self):
        # for each palm (left, right): how far the ball's surface is from touching it, and how squarely it faces the ball
        to_ball = self.ball.data.root_link_pos_w[:, None] - self.robot.data.site_pos_w[:, self.palms]
        dist = to_ball.norm(dim=-1)
        return (dist - palm_reach).clamp(min=0.0), (self.palm_normals() * to_ball).sum(-1) / dist.clamp(min=1e-6)

    def feel(self):
        # record what the ball touched first, once per step after physics: over() calls it before the rewards read it and the reset wipes it
        if self.felt_at == self._env.common_step_counter:
            return
        self.felt_at = self._env.common_step_counter
        hit = self.sensor.data.force_history.norm(dim=-1) > 0  # [envs, shapes, physics steps], newest first
        group = (hit * self.part[:, None]).amax(dim=1).flip(1)  # the highest group touched in each physics step, oldest first
        earliest = group.gather(1, (group > 0).float().argmax(dim=1, keepdim=True)).squeeze(1)
        self.new = self.kicked & (self.first == 0) & (earliest > 0)
        self.first = torch.where(self.new, earliest, self.first)
        for i, p in enumerate(PARTS, 1):
            self.metrics[f"touch_{p}"][:] = (self.first == i).float()
        # the first hand to touch the ball: the push's direction at its first physics step against that palm's normal
        push = self.palm_touch.data.force_history.flip(2)  # [envs, hands, physics steps oldest first, 3], hand -> ball
        hit = push.norm(dim=-1) > 0
        when = torch.where(hit.any(dim=2), hit.float().argmax(dim=2), 9)
        hand = when.argmin(dim=1)
        rows = torch.arange(len(hand), device=self.device)
        p = push[rows, hand, when[rows, hand].clamp(max=3)]
        f = (self.palm_normals()[rows, self.palm_side[hand]] * p).sum(-1) / p.norm(dim=-1).clamp(min=1e-9)
        new_palm = self.kicked & ~self.palmed & hit.flatten(1).any(dim=1)
        self.facing = torch.where(new_palm, f, self.facing)
        self.palmed |= new_palm
        hand_first = self.first == list(PARTS).index("hand") + 1
        self.metrics["touch_palm"][:] = (hand_first & self.palmed & (self.facing > 0.5)).float()
        self.metrics["touch_back"][:] = (hand_first & self.palmed & (self.facing < -0.5)).float()

    def touched(self, part):
        # True where `part` (a PARTS key) was the first thing the ball touched this episode
        self.feel()
        return self.first == list(PARTS).index(part) + 1

    @property
    def command(self):
        return self.cue()[:, None]

    def stage(self):
        # stage.txt is re-read at most once a second: write a new number and the next shots follow, no restart
        if self.cfg.stage_file and time.monotonic() - self.read_at > 1.0:
            self.read_at = time.monotonic()
            f = Path(self.cfg.stage_file)
            if f.exists():
                try:
                    self.cfg.stage = min(max(int(f.read_text().strip()), 1), len(self.cfg.stages))
                except ValueError:
                    pass
        return self.cfg.stage

    def aim(self, env_ids, speed, y, z, wait, cue_error):
        # a ballistic shot from the spot that crosses the goal line at (y, z)
        start = (self.rest + torch.tensor([0.0, 0.0, 0.01], device=self.device)).repeat(len(env_ids), 1)  # 1 cm up: no rolling start
        t = spot_x / speed
        vel = torch.stack([-speed, y / t, (z - start[:, 2] + 0.5 * g * t**2) / t], dim=1)
        cross = (spot_x - keeper_x) / speed
        target = start + vel * cross[:, None]
        target[:, 2] -= 0.5 * g * cross**2
        self.start[env_ids], self.vel[env_ids], self.target[env_ids], self.cross_time[env_ids] = start, vel, target, cross
        self.wait[env_ids], self.cue_error[env_ids] = wait, cue_error

    def put_ball(self, env_ids, pos, vel):
        still = torch.tensor([1.0, 0, 0, 0], device=self.device).repeat(len(env_ids), 1)
        self.ball.write_root_link_pose_to_sim(torch.cat([self.origins()[env_ids] + pos, still], dim=1), env_ids=env_ids)
        self.ball.write_root_link_velocity_to_sim(torch.cat([vel, torch.zeros_like(vel)], dim=1), env_ids=env_ids)

    def _resample_command(self, env_ids):
        # called on reset: draw this episode's shot from the current stage and put the ball on the spot
        n, cfg = len(env_ids), self.cfg
        stage = self.stage()
        uniform = lambda lo, hi: torch.rand(n, device=self.device) * (hi - lo) + lo

        def draw(s):
            (slow, fast), (inner, outer), (low, high) = cfg.stages[s - 1]
            side = torch.where(torch.rand(n, device=self.device) < 0.5, -1.0, 1.0)
            return uniform(slow, fast), side * uniform(inner, outer), uniform(low, high)

        speed, y, z = draw(stage)
        if stage > 5:  # stages 6-7 drill the far sides; `keep` of the shots still go anywhere in the goal, as in stage 5
            whole = torch.rand(n, device=self.device) < cfg.keep
            speed, y, z = (torch.where(whole, b, a) for a, b in zip((speed, y, z), draw(5)))
        self.aim(env_ids, speed, y, z, wait=uniform(*cfg.wait), cue_error=uniform(-cfg.cue_error, cfg.cue_error))
        self.kicked[env_ids] = False
        self.scored[env_ids] = False
        self.first[env_ids] = 0
        self.facing[env_ids] = 0.0
        self.palmed[env_ids] = False
        self.metrics["miss"][env_ids] = 2.0
        self.metrics["saved"][env_ids] = 0.0
        self.metrics["stage"][env_ids] = float(stage)
        self.metrics["speed"][env_ids] = speed
        self.put_ball(env_ids, self.rest, torch.zeros(n, 3, device=self.device))

    def _update_command(self, env_ids):
        # every step: kick the balls whose wait is over
        kick = (~self.kicked & (self.now() >= self.wait)).nonzero().flatten()
        if len(kick) > 0:
            self.kicked[kick] = True
            self.kick_time[kick] = self.now()[kick]
            self.put_ball(kick, self.start[kick], self.vel[kick])
            self._env.sim.forward()

    def _update_metrics(self):
        eta = self.true_eta()
        crossing = (eta <= 0) & (eta > -self._env.step_dt)  # the step the ball passes the keeper's plane
        self.metrics["miss"][crossing] = self.gap()[crossing]
        self.scored = self.goal()

    def goal(self):
        b = self.ball.data.root_link_pos_w - self.origins()
        return self.scored | (self.kicked & (b[:, 0] < 0) & (b[:, 1].abs() < half_width) & (b[:, 2] < height))

    def bounced(self):
        return self.kicked & (self.ball.data.root_link_lin_vel_w[:, 0] > 0.5)

    def _debug_vis_impl(self, visualizer):
        # a green ball in the viewer where the shot will cross the keeper's plane
        for i in visualizer.get_env_indices(self.num_envs):
            if self.kicked[i]:
                visualizer.add_sphere((self.target[i] + self.origins()[i]).cpu().numpy(), radius, (0.2, 0.9, 0.3, 0.35), label=f"truth_{i}")


@dataclass(kw_only=True)
class KickCfg(CommandTermCfg):
    resampling_time_range: tuple = (1e9, 1e9)  # one shot per episode: only a reset draws a new one
    stages: tuple = STAGES
    stage: int = 1                     # 1 to 7; stage.txt overrides it whenever the file exists
    keep: float = 0.25                 # stages 6-7: this share of shots still goes anywhere in the goal, so the middle isn't forgotten
    stage_file: str = str(STAGE_FILE)  # "" ignores the file
    wait: tuple = (1.3, 2.3)           # seconds from reset to the kick
    runup: float = 1.0                 # the cue counts down over the last second before the kick
    cue_error: float = 0.2             # how far off the cue can be, in seconds

    def build(self, env):
        return Kick(self, env)
