import os
import re
import time
from dataclasses import dataclass

import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

from .pitch import BALL_RADIUS, GOAL_HALF_WIDTH, GOAL_HEIGHT, KEEPER_X, SPOT_X


GRAVITY = 9.81
PARDIR = os.path.realpath(os.path.dirname(__file__))
STAGE_FILE = os.path.join(os.path.dirname(PARDIR), "stage.txt")

# (speed m/s, distance from the middle m, height m), each one is (low, high)
STAGES = (
    ((8.0, 11.0), (0.5, 1.1), (0.3, 1.2)),
    ((8.0, 14.0), (0.4, 1.6), (0.15, 1.4)),
    ((10.0, 18.0), (0.3, 2.1), (0.15, 1.6)),
    ((10.0, 22.0), (0.0, 2.45), (0.1, 1.65)),
    ((6.0, 27.0), (0.0, 2.5), (0.1, 1.65)),
    ((6.0, 27.0), (1.8, 2.5), (0.1, 1.65)),  # by the posts, top to bottom
    ((6.0, 27.0), (1.8, 2.5), (1.2, 1.65)),  # top corners
)

# body part: its collision geoms. if two get hit in the same physics step, the later one counts
PARTS = {
    "hand": "hand|wrist",
    "arm": "elbow|shoulder",
    "leg": "hip|thigh|shin|linkage|foot",
    "torso": "torso|pelvis",
    "head": "head",
}

PALM_AXIS = ((0.0, -1.0, 0.0), (0.0, 1.0, 0.0))  # palms face each other in the zero pose
PALM_REACH = BALL_RADIUS + 0.035  # ball center to palm site when touching, the hand is a 3.5 cm capsule


def get_shooter(env) -> "Shooter":
    return env.command_manager.get_term("kick")


def get_touch_sensor_cfg() -> ContactSensorCfg:
    # force between the ball and every collision geom, for all 4 physics steps of a policy step
    return ContactSensorCfg(
        name="ball_touch",
        primary=ContactMatch(mode="geom", pattern=".*_collision", entity="robot"),
        secondary=ContactMatch(mode="geom", pattern="ball", entity="ball"),
        fields=("force",),
        history_length=4,
    )


def get_palm_sensor_cfg() -> ContactSensorCfg:
    # just the hands, in world axes so we can tell which side of the hand hit the ball
    return ContactSensorCfg(
        name="palm_touch",
        primary=ContactMatch(mode="geom", pattern=r"(left|right)_hand_collision", entity="robot"),
        secondary=ContactMatch(mode="geom", pattern="ball", entity="ball"),
        fields=("force", "normal", "tangent"),
        global_frame=True,
        history_length=4,
    )


class Shooter(CommandTerm):
    def __init__(self, cfg: "ShooterCfg", env) -> None:
        super().__init__(cfg, env)
        zeros = lambda *shape: torch.zeros(self.num_envs, *shape, device=self.device)

        self.robot, self.ball = env.scene["robot"], env.scene["ball"]
        self.palms, _ = self.robot.find_sites(("left_palm", "right_palm"), preserve_order=True)
        self.touch_sensor = env.scene["ball_touch"]
        self.palm_sensor = env.scene["palm_touch"]

        # the shot
        self.wait, self.cue_error = zeros(), zeros()
        self.kick_time, self.cross_time = zeros(), zeros()
        self.start, self.vel, self.target = zeros(3), zeros(3), zeros(3)
        self.kicked = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.scored = torch.zeros_like(self.kicked)
        self.spot = torch.tensor([SPOT_X, 0.0, BALL_RADIUS], device=self.device)
        self.last_read = -9.0

        # what the ball touched first, 1-5 in PARTS order, 0 is nothing yet
        part_ids = []
        for name in self.touch_sensor.primary_names:
            for i, pattern in enumerate(PARTS.values(), 1):
                if re.search(pattern, name):
                    part_ids.append(i)
                    break
        self.parts = torch.tensor(part_ids, device=self.device)
        self.first_touch = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.new_touch = torch.zeros_like(self.kicked)  # first touch happened this step
        self.last_touch_update = -1

        # which side of the hand met the ball: 1 palm, 0 edge, -1 back
        self.palm_side = torch.tensor(
            [0 if "left" in name else 1 for name in self.palm_sensor.primary_names], device=self.device
        )
        self.palm_axis = torch.tensor(PALM_AXIS, device=self.device)
        self.facing = zeros()
        self.palmed = torch.zeros_like(self.kicked)

        # logged as Metrics/kick/<name> when an episode ends
        names = ["saved", "miss", "stage", "speed"]
        names += [f"touch_{part}" for part in PARTS] + ["touch_palm", "touch_back"]
        for name in names:
            self.metrics[name] = zeros()

    @property
    def command(self) -> torch.Tensor:
        return self.get_cue()[:, None]

    def get_time(self) -> torch.Tensor:
        return self._env.episode_length_buf.float() * self._env.step_dt

    def get_origins(self) -> torch.Tensor:
        return self._env.scene.env_origins

    def get_relative(self, point: torch.Tensor) -> torch.Tensor:
        # a point on this env's pitch, seen from the pelvis
        robot = self.robot.data
        return quat_apply_inverse(robot.root_link_quat_w, point + self.get_origins() - robot.root_link_pos_w)

    def get_eta(self) -> torch.Tensor:
        # seconds until the ball reaches the keeper, 9 before the kick
        eta = self.kick_time + self.cross_time - self.get_time()
        return torch.where(self.kicked, eta, torch.full_like(self.wait, 9.0))

    def get_cue(self) -> torch.Tensor:
        # the run-up: 1 before it starts, 0 at the kick, off by up to cue_error seconds
        return ((self.wait + self.cue_error - self.get_time()) / self.cfg.runup).clamp(0.0, 1.0)

    def get_palm_gaps(self) -> torch.Tensor:
        # each palm's distance to where the ball crosses, closest first
        palms = self.robot.data.site_pos_w[:, self.palms] - self.get_origins()[:, None]
        return torch.norm(palms - self.target[:, None], dim=-1).sort(dim=1).values

    def get_gap(self) -> torch.Tensor:
        return self.get_palm_gaps()[:, 0]

    def get_palm_normals(self) -> torch.Tensor:
        # which way each palm faces in world axes (left, right)
        quat = self.robot.data.site_quat_w[:, self.palms]
        return quat_apply(quat, self.palm_axis.expand(quat.shape[0], 2, 3))

    def get_palm_contact(self) -> tuple:
        # for each palm: how far the ball is from touching it, and how much the palm faces it
        to_ball = self.ball.data.root_link_pos_w[:, None] - self.robot.data.site_pos_w[:, self.palms]
        dist = to_ball.norm(dim=-1)
        gap = (dist - PALM_REACH).clamp(min=0.0)
        facing = (self.get_palm_normals() * to_ball).sum(-1) / dist.clamp(min=1e-6)
        return gap, facing

    def update_touches(self) -> None:
        # once per step after physics, is_over() calls this before the rewards read it and before reset wipes it
        if self.last_touch_update == self._env.common_step_counter:
            return
        self.last_touch_update = self._env.common_step_counter

        # first part the ball touched
        hit = self.touch_sensor.data.force_history.norm(dim=-1) > 0  # (envs, geoms, physics steps) newest first
        part = (hit * self.parts[:, None]).amax(dim=1).flip(1)  # highest part hit per physics step, oldest first
        earliest = part.gather(1, (part > 0).float().argmax(dim=1, keepdim=True)).squeeze(1)
        self.new_touch = self.kicked & (self.first_touch == 0) & (earliest > 0)
        self.first_touch = torch.where(self.new_touch, earliest, self.first_touch)
        for i, name in enumerate(PARTS, 1):
            self.metrics[f"touch_{name}"][:] = (self.first_touch == i).float()

        # first hand to touch the ball: its push against that palm's normal
        push = self.palm_sensor.data.force_history.flip(2)  # (envs, hands, physics steps oldest first, 3)
        hit = push.norm(dim=-1) > 0
        when = torch.where(hit.any(dim=2), hit.float().argmax(dim=2), 9)
        hand = when.argmin(dim=1)
        rows = torch.arange(len(hand), device=self.device)
        first_push = push[rows, hand, when[rows, hand].clamp(max=3)]
        normal = self.get_palm_normals()[rows, self.palm_side[hand]]
        facing = (normal * first_push).sum(-1) / first_push.norm(dim=-1).clamp(min=1e-9)
        new_palm = self.kicked & ~self.palmed & hit.flatten(1).any(dim=1)
        self.facing = torch.where(new_palm, facing, self.facing)
        self.palmed |= new_palm

        hand_first = self.first_touch == list(PARTS).index("hand") + 1
        self.metrics["touch_palm"][:] = (hand_first & self.palmed & (self.facing > 0.5)).float()
        self.metrics["touch_back"][:] = (hand_first & self.palmed & (self.facing < -0.5)).float()

    def is_first_touch(self, part: str) -> torch.Tensor:
        self.update_touches()
        return self.first_touch == list(PARTS).index(part) + 1

    def is_goal(self) -> torch.Tensor:
        ball = self.ball.data.root_link_pos_w - self.get_origins()
        in_goal = (ball[:, 0] < 0) & (ball[:, 1].abs() < GOAL_HALF_WIDTH) & (ball[:, 2] < GOAL_HEIGHT)
        return self.scored | (self.kicked & in_goal)

    def has_bounced(self) -> torch.Tensor:
        return self.kicked & (self.ball.data.root_link_lin_vel_w[:, 0] > 0.5)

    def get_stage(self) -> int:
        # stage.txt is read at most once a second, so a new number changes the next shots without a restart
        if self.cfg.stage_file and time.monotonic() - self.last_read > 1.0:
            self.last_read = time.monotonic()
            if os.path.exists(self.cfg.stage_file):
                try:
                    with open(self.cfg.stage_file) as f:
                        stage = int(f.read().strip())
                    self.cfg.stage = min(max(stage, 1), len(self.cfg.stages))
                except ValueError:
                    pass
        return self.cfg.stage

    def aim(self, env_ids, speed, y, z, wait, cue_error) -> None:
        # a shot from the spot that crosses the goal line at (y, z)
        start = self.spot + torch.tensor([0.0, 0.0, 0.01], device=self.device)  # 1 cm up so it doesn't roll
        start = start.repeat(len(env_ids), 1)
        t = SPOT_X / speed
        vel = torch.stack([-speed, y / t, (z - start[:, 2] + 0.5 * GRAVITY * t**2) / t], dim=1)
        cross_time = (SPOT_X - KEEPER_X) / speed
        target = start + vel * cross_time[:, None]
        target[:, 2] -= 0.5 * GRAVITY * cross_time**2

        self.start[env_ids] = start
        self.vel[env_ids] = vel
        self.target[env_ids] = target
        self.cross_time[env_ids] = cross_time
        self.wait[env_ids] = wait
        self.cue_error[env_ids] = cue_error

    def set_ball(self, env_ids, pos, vel) -> None:
        still = torch.tensor([1.0, 0, 0, 0], device=self.device).repeat(len(env_ids), 1)
        pose = torch.cat([self.get_origins()[env_ids] + pos, still], dim=1)
        self.ball.write_root_link_pose_to_sim(pose, env_ids=env_ids)
        self.ball.write_root_link_velocity_to_sim(torch.cat([vel, torch.zeros_like(vel)], dim=1), env_ids=env_ids)

    def _resample_command(self, env_ids) -> None:
        # new episode: pick this episode's shot and put the ball on the spot
        n = len(env_ids)
        stage = self.get_stage()
        uniform = lambda low, high: torch.rand(n, device=self.device) * (high - low) + low

        def get_shot(stage):
            (slow, fast), (inner, outer), (low, high) = self.cfg.stages[stage - 1]
            side = torch.where(torch.rand(n, device=self.device) < 0.5, -1.0, 1.0)
            return uniform(slow, fast), side * uniform(inner, outer), uniform(low, high)

        speed, y, z = get_shot(stage)
        if stage > 5:
            # stages 6-7 only drill the sides, so some shots still go anywhere like stage 5
            anywhere = torch.rand(n, device=self.device) < self.cfg.keep
            speed_5, y_5, z_5 = get_shot(5)
            speed = torch.where(anywhere, speed_5, speed)
            y = torch.where(anywhere, y_5, y)
            z = torch.where(anywhere, z_5, z)

        wait = uniform(*self.cfg.wait)
        cue_error = uniform(-self.cfg.cue_error, self.cfg.cue_error)
        self.aim(env_ids, speed, y, z, wait, cue_error)

        self.kicked[env_ids] = False
        self.scored[env_ids] = False
        self.first_touch[env_ids] = 0
        self.facing[env_ids] = 0.0
        self.palmed[env_ids] = False
        self.metrics["miss"][env_ids] = 2.0
        self.metrics["saved"][env_ids] = 0.0
        self.metrics["stage"][env_ids] = float(stage)
        self.metrics["speed"][env_ids] = speed
        self.set_ball(env_ids, self.spot, torch.zeros(n, 3, device=self.device))

    def _update_command(self, env_ids) -> None:
        # kick every ball whose wait is over
        kick = (~self.kicked & (self.get_time() >= self.wait)).nonzero().flatten()
        if len(kick) > 0:
            self.kicked[kick] = True
            self.kick_time[kick] = self.get_time()[kick]
            self.set_ball(kick, self.start[kick], self.vel[kick])
            self._env.sim.forward()

    def _update_metrics(self) -> None:
        eta = self.get_eta()
        crossing = (eta <= 0) & (eta > -self._env.step_dt)  # the step the ball passes the keeper
        self.metrics["miss"][crossing] = self.get_gap()[crossing]
        self.scored = self.is_goal()

    def _debug_vis_impl(self, visualizer) -> None:
        # green ball in the viewer where the shot will cross the keeper
        for i in visualizer.get_env_indices(self.num_envs):
            if self.kicked[i]:
                pos = (self.target[i] + self.get_origins()[i]).cpu().numpy()
                visualizer.add_sphere(pos, BALL_RADIUS, (0.2, 0.9, 0.3, 0.35), label=f"truth_{i}")


@dataclass(kw_only=True)
class ShooterCfg(CommandTermCfg):
    resampling_time_range: tuple = (1e9, 1e9)  # one shot per episode, only a reset picks a new one
    stages: tuple = STAGES
    stage: int = 1  # 1 to 7, stage.txt overrides this when it exists
    keep: float = 0.25  # stages 6-7: share of shots that still go anywhere
    stage_file: str = STAGE_FILE  # "" to ignore the file
    wait: tuple = (1.3, 2.3)  # seconds from reset to the kick
    runup: float = 1.0  # the cue counts down over the last second
    cue_error: float = 0.2  # how far off the cue can be, in seconds

    def build(self, env) -> Shooter:
        return Shooter(self, env)
