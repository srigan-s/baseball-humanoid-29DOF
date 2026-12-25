# RoboBatter: why a humanoid missed before it swung

One pitch stopped the robot 0.548 seconds after launch. The ball was
still in the air. The bat hadn't started moving forward. The first thing
to go wrong was under the robot's **left foot**.

This is a two-handed batting experiment with a simulated Unitree G1.
The goal is modest but measurable: strike a descending lob with the
barrel, keep both hands on a free bat, and settle back into stance without
stepping. The most useful change came from asking what the controller
should do when the ball tracker isn't sure.

On **24 new slow lobs**, predictive timing produced **22 controlled
returns (91.7%)**, compared with 17 for fixed timing. Adding a learned
correction didn't change which pitches passed. Counting only where
the ball landed would have reversed the ranking.

![Two synchronized MuJoCo views of the robot winding up, striking the ball and recovering](experiments/robobatter/stroke.gif)

*Figure 1. The repaired foot-contact case, validation seed 20033, with
model predictive control (MPC) alone. Both cameras show the same simulation.
Playback slows to one-tenth speed from 0.90 to 1.05 seconds. The close-up
shows the barrel meeting the ball at about 0.964 seconds.*

## The bat can fall

The G1 has 29 actuated joints and a free pelvis. A 0.90 kg bat starts
between two simulated grippers. Each wrist has opposing spring-loaded
finger banks with contact pads. The handle isn't welded to either hand:
open the grippers and gravity takes over. These are custom simulated
grippers, not a claim about the stock G1 hands.

The ball weighs 145 g. It starts 1.2 m in front of the interception
plane, rises, then descends under gravity. MuJoCo advances in 1 ms steps.
Every 10 ms, a whole-body controller computes joint torques while a
separate tracker gets a noisy position measurement. The controller sees
simulator state for the robot, but the planner doesn't get the true
launch velocity or destination. There's no drag or spin in these lobs.

The stroke is deliberately short. Both hands share one bat trajectory.
A constrained inverse-kinematics solve keeps their relative pose
consistent, and the torque controller coordinates the arms, waist and
legs. MPC updates a center-of-mass plan every 40 ms. If any of the four
contact points under either foot lifts, the trial stops.

## Two failures that more training didn't fix

With four training episodes per level, the original system passed two of
four variable-height pitches. Repeating with 128 episodes per level
produced exactly the same two failures. Turning off the learned
corrections reproduced both. That made it possible to debug the planner
without waiting for another training run.

**Seed 20032: a missed decision.** The tracker fits a ballistic trajectory
to noisy samples and predicts where the ball will cross three nearby
planes. The last feasible stroke was 49 ms from windup. The planner
waited until 40 ms, by which point the predicted crossing was too low.
The new planner commits up to two camera frames earlier, at 60 ms. It
still checks height, uncertainty, reach and joint motion. The cost is
giving up two potential observations before making an irreversible choice.

**Seed 20033: chasing noise.** The original plan asked the hands to move
12 mm sideways during a 290 ms windup. The left foot dropped to three
contacts while the right carried about 288 N. Instead of aiming at the
center of every noisy estimate, the planner now takes the point in its
one-standard-deviation interval nearest the centerline. If the interval
includes zero, it commands no sideways shift. On this replay the revised
plan asks for about 2 mm. The contact guard hasn't changed.

![Left and right foot loads during the repaired stroke](experiments/robobatter/support.png)

*Figure 2. Vertical support during the MPC replay in Figure 1, sampled
every 10 ms. Total load alone can't prove all corners are touching;
the simulation checks the contacts separately every millisecond.*

## What the neural network controls

The policy makes **one decision per pitch**, after 140 ms. Its 94 inputs
combine joint positions and velocities, estimated body orientation and
velocity, foot contact indicators, ball position and velocity with their
uncertainties, reconstructed barrel pose and twist, time to crossing and
a phase flag. The policy doesn't output torques.

| Correction | Maximum magnitude |
|---|---:|
| Timing offset | 8 ms |
| Sideways shift | 4 mm |
| Stroke angle | 0.003 rad |
| Swing duration | 15 ms |
| Waist yaw scale | 0.02 |

The controller checks the adjusted plan again. If it's infeasible, the
original plan stands. If the planner declines the pitch, the network
can't force a swing. That's why the first failure was out of reach of
reinforcement learning.

The CPU experiment uses Stable-Baselines3 PPO with a feed-forward policy,
four episodes per update, three optimization epochs and seed 210. The
reward favors active barrel contact, forward velocity, a fair landing and
recovery. Costs include timing error, sideways exit velocity, grip error,
foot slip, effort, abrupt commands, unsafe motion and failed trials.
The [reward implementation](../src/humanoid_wbc/tasks/batting_rl.py)
gives the exact weights.

## Training and evaluation

A stationary tee strike comes first. Subsequent levels add height, speed,
lateral variation, missed observations and an outlier, then bat mass and
pad friction changes. Level 8 widens the height and lateral range. Each
level requires at least three of four validation passes with no falls,
joint-limit violations or torque violations. Training starts at seed bank
0, validation at 20000. The two repaired pitches are development cases,
not independent evidence of generalization.

The revised run cleared the [tee](experiments/robobatter/tee.json)
and **all seven moving-pitch gates**, including 4/4 on Level 3. It passed
25 of 28 training episodes and 28 of 28 curriculum validation trials.
Each level only had four validation pitches. That is enough to advance,
not enough to claim mastery. [Training and per-level results](experiments/robobatter/learning.json)

For the separate comparison, each controller faced the same 24 pitches
(40100–40123), outside the original six-pitch study. Horizontal speeds
were sampled from 1.14–1.18 or 1.32–1.38 m/s, outside the training range.
All four systems saw the same sensor prefix. The comparison uses the
last curriculum checkpoint, not a winner chosen on these pitches.

**Contact** means the barrel hit during an active stroke. **Fair** means
the first landing was within the experiment's target rectangle, 0.46–2 m
forward in world coordinates and within 0.25 m of center. **Pass**
requires a forward exit, maintained grip, and recovery to a settled ready
pose for at least 100 ms. Fair landing and passing are separate outcomes.

| Controller | Contact | Fair | Pass | Mean timing error | Forward exit |
|---|---:|---:|---:|---:|---:|
| Fixed timing | 24/24 | 24/24 | 17/24 | 49.5 ms | 0.79 m/s |
| Predictive | 22/24 | 22/24 | 22/24 | 9.8 ms | 0.51 m/s |
| MPC | 22/24 | 22/24 | 22/24 | 9.7 ms | 0.49 m/s |
| MPC + PPO | 22/24 | 22/24 | 22/24 | 9.8 ms | 0.47 m/s |

*Timing is absolute error relative to planned contact. Both means use
only active contacts. The 95% Wilson intervals for pass rate are 51–85%
for fixed timing and 74–98% for each adaptive controller. There are 96
simulations but only 24 distinct pitches.*

![Paired trial outcomes for each controller, arranged by pitch seed](experiments/robobatter/outcomes.png)

*Figure 3. Each column holds the pitch constant. Seven fixed swings lost
grip. All three adaptive controllers declined the same two pitches.*

## When a fair ball hides a failure

Fixed timing had the highest forward speed and landed every ball in
the target. But in seven trials, the measured normal force at one hand
reached zero. Even the worst positional grip error in those seven was
under 1.4 mm. A position-only score would have missed every one.

Conversely, on seeds 40106 and 40117 the ball touched the stationary
barrel after the adaptive planner declined to swing. A collision counter
would have awarded two extra hits. Neither counts here. Across the 96
trials there were no recorded falls, joint-limit or torque violations.
[Inspect the trials](experiments/robobatter/trials.json) or the
[metrics and intervals](experiments/robobatter/summary.json).

## What remains open

The strongest result is the timing change, not evidence that PPO learned
to bat. The learned timing offset varied by just 0.034 ms across the
24 pitches. A longer study would need multiple training seeds and a
fresh evaluation bank to distinguish a useful correction from a nearly
constant bias. The two no-swings also point to a limitation of the
action space: the policy can't revise the planner's decision.

This is an upright return of a slow lob, not a regulation swing. The
feet stay planted, the robot starts with the bat in hand, and the
grippers and contact parameters haven't been validated on hardware.

## A separate experiment: swinging across home plate

![Timed two-handed swing at a machine pitch, viewed from the field and above](experiments/robobatter/at-bat.gif)

The upright stroke above puts the bat's weight almost directly over the
hands. Turn the bat sideways and gravity now tries to pry it out of the
grip. For this demonstration the controller estimates the opposing loads
at the two hands from the bat's mass and center of mass. The simulated
finger springs are stiffer (4,000 instead of 1,800 N/m). The bat still
moves only through contacts and gravity.

The first version turned the bat just 23°. It made contact, but looked
like a tap. The new stroke starts from a wider, bent-knee stance. The
pelvis leads the turn while the waist carries the hands around the body.
The arms lower the barrel to meet the pitch and raise it again on the
opposite side. Both hands follow the same bat pose, so changing the timing
also changes their target velocities and accelerations together.

| Measured pose | Pelvis yaw | Torso yaw | Bat yaw | Barrel center height |
|---|---:|---:|---:|---:|
| Loaded | −13° | −94° | −95° | 1.55 m |
| First contact | +2° | 0° | −1° | 0.99 m |
| High finish | +13° | +93° | +96° | 1.56 m |

*Figure 4. Both views show the [same simulation](experiments/robobatter/at-bat.json)
at camera seed 0, slowed to one-tenth speed around impact. Yaw is measured
in the field frame. The pelvis crossed zero 100 ms before the torso.
The bat swept 191° in the overhead view, not 191° at a single joint.*

The swing is already underway when the machine releases the ball at
2.375 s. A ballistic Kalman filter gets noisy positions every 10 ms.
After 200 ms of flight, it estimates when the ball will cross the plate.
If the timing uncertainty is below 25 ms (one standard deviation), the
controller blends in at most 4 ms of correction over 220 ms. Otherwise
the original timing stands. The robot uses simulator joint and base state;
the ball tracker is not a robot state estimator.

In the replay, the barrel met the ball at **2.829 s** while moving
2.05 m/s toward the machine. Contact reversed the ball's forward velocity
from −3.50 to +2.06 m/s. It landed 0.82 m upfield, between the foul lines.
MPC planned balance throughout the swing. All eight foot corners stayed
in contact, peak slip was 0.99 mm, and the lowest summed pad normal force
on either hand was 15.3 N. The robot returned to a settled stance
2.58 s after impact.

Camera seeds 0–7 all produced fair returns and recovery **on the same
machine pitch**. This tests sensitivity to measurement noise, not a range
of pitches. The planted feet rule out a stride or rear-foot pivot. This
is a model-based practice swing, not a learned result or part of the
24-pitch comparison. Run `uv run mjpython -m humanoid_wbc.simulation.viewer --task at-bat`
and press **Z** to switch views. Append `--trial 1` to change the camera seed.

## Reproduce the study

From the repository root, replay either repaired pitch without training.
Use `python` instead of `mjpython` on Linux. Press **R** to replay or
**P** to pause.

```sh
uv run --frozen mjpython -m humanoid_wbc.simulation.viewer --task batting --validation-level 3 --trial 2
uv run --frozen mjpython -m humanoid_wbc.simulation.viewer --task batting --validation-level 3 --trial 3
```

To train, compare, regenerate the figures and watch the learned Level 3
policy, run each command after the previous one finishes. Only load
trusted local checkpoints.

```sh
uv run --frozen --extra batting python -m humanoid_wbc.tasks.batting_rl --curriculum --steps 4 --output artifacts/release
uv run --frozen --extra batting python -m humanoid_wbc.tasks.batting_benchmark --start-index 100 --count 24 --checkpoint artifacts/release/policy.zip --output artifacts/release/paired
uv run --frozen python -m humanoid_wbc.tasks.batting_figures artifacts/figures --trials artifacts/release/paired/trials.json
uv run --frozen --extra batting mjpython -m humanoid_wbc.simulation.viewer --task batting --validation-level 3 --trial 3 --checkpoint artifacts/release/level-3.zip
```

The evaluation design was inspired by [Pioneer's bimanual badminton
study](https://pioneerhumanoid.ca/blog/badminton-bimanual-rl/). Here the
hands cooperate on a single implement rather than choosing which arm
returns the shot. See the [controller notes](math/M18_M24.md) for the
trajectory equations and scoring details.
