# RoboBatter: what PPO learned and what the controller had to solve

The hardest part of hitting a baseball with a simulated Unitree G1
wasn't getting the barrel to the ball. It was keeping the bat in both
hands afterward.

![A 60-foot pitch and two-handed return, seen from the field, overhead and along the full lane](experiments/robobatter/at-bat.gif)

*The 60-foot drill. The lower camera follows the ball from right to left.
The ring marks its simulated position. Playback slows during flight and
again around contact. This is the 20 g practice ball, not the 145 g baseball.*

Two experiments answer different questions. In the **60-foot drill**
above, a machine launches a ball at 40.64 m/s horizontally (90.9 mph).
The robot completes a full practice swing with the light ball. With the
same launch and a regulation-mass baseball, one hand loses contact.
This swing uses model predictive control (MPC), **not a learned policy**.

In the **learning study**, the robot faces slower, variable lobs with
the 145 g ball. Can proximal policy optimization (PPO) improve an already
working controller? On 24 held-out pitches, predictive timing produced
22 controlled returns versus 17 for fixed timing. Adding PPO to MPC
changed **none** of the pass/fail outcomes. Here's how the robot got
from its first joint command to those two experiments.

## M0–M6: why a hand target needs a balance controller

**M0 — Build a reproducible plant.** The [pinned G1 model](../assets/provenance.md)
has 29 motors, but the pelvis can also translate and rotate. The robot
alone has 36 position coordinates and 35 velocities because a quaternion
stores orientation with four numbers but angular velocity has three.
The first 1,000 simulation steps checked model loading and finite state.
The stock position servos holding a pose didn't prove unsupported balance.

**M1 — Connect joint motion to the hand.** Forward kinematics gives the
hand pose. Its Jacobian maps joint and base velocities to hand velocity;
the transpose maps a hand force and moment back to generalized forces.
The six base components have no motors. Damped inverse kinematics (IK)
and finite-difference checks established the [frame conventions](math/M0_M2.md)
before attempting a floating-base reach.

**M2 — Separate moving a joint from balancing the body.** Proportional
and derivative feedback correct position and velocity errors. Adding
gravity compensation cut settled shoulder error from 0.0281 to 0.000109
rad in the fixed-base test. Separately, a linear inverted pendulum model
(LIPM) and linear quadratic regulator (LQR) showed why a desired center
of pressure outside the feet cannot simply be commanded.

**M3 — Distribute the load.** A static force allocator asks whether eight
foot corners can produce a requested net force and moment without pulling
on the floor or exceeding friction. The swing needs the dynamic version
of that question because the arms and torso accelerate.

**M4 — Solve for motor torques.** Every 10 ms the [whole-body quadratic
program](math/M4.md) solves for 35 accelerations, 29 motor torques and
24 corner-force components. Dynamics, rigid-foot motion, friction and
motor bounds are constraints. Posture, hand tracking and center-of-mass
motion compete as weighted objectives. Only the torques go to the robot.
The solver constrains each foot's six independent motions, not eight
independent corner accelerations: a rotating foot has centripetal terms
that a zero-acceleration target at every corner would contradict.

**M5 — Reach without stepping.** A smooth hand trajectory supplies
position, velocity and acceleration. Adding a Cartesian hand objective
kept [three reach errors](math/M5_M6.md) below 6 mm. Tracking posture
alone missed the 10 mm target twice. That distinction matters when the
barrel has to pass through a particular point, not just look right.

**M6 — Count stops honestly.** Matched torso pushes tested recovery,
foot slip and the actual impulse delivered before any stop. A trial
that ends early without a fall is not a recovery. That rule also
governs the baseball results.

## M7–M14: what the controller knows and when it can act

**M7 — Check the numerical core.** [C++17 and Eigen](math/M7.md) implement
planar kinematics, bounded LQR feedback and exact pendulum updates.
Python parity checks isolate numerical mistakes. The full controller
wasn't ported: Python still assembles the optimization problems.

**M8 — Estimate the floating base.** A [contact-aided error-state Kalman
filter](math/eskf.md) integrates timestamped gyroscope and accelerometer
readings. Its 21 error coordinates cover position, velocity, orientation,
two sensor biases and two foot anchors. Encoders and trusted contact
limit drift relative to those anchors; they cannot recover absolute
world yaw. This estimator supplies features to PPO. The batting torque
controller itself reads simulator robot state.

**M9 — Look ahead.** [MPC](math/M9.md) predicts horizontal center-of-mass
position and velocity over 20 steps of 40 ms. It penalizes large pressure
shifts, keeps the predicted center of pressure inside an inset support
rectangle and applies only the first command. A rejected plan falls back
to bounded LQR. Even a feasible pendulum plan cannot guarantee that all
eight corners of the actual robot stay down.

**M10 — Coordinate two hands.** [Fifth-degree trajectories](math/M10.md)
join poses without jumps in desired velocity or acceleration. Retiming
keeps references within limits, and replanning can brake or redirect a
reach. At this stage the two palms followed related targets in empty
space. There was no object to drop.

**M11 — Measure what the model missed.** The [disturbance observer](math/M11.md)
compares measured horizontal acceleration with what the previous solve
predicted. It filters the difference over 80 ms and limits the correction
to 0.30 m/s² **before** the torque solve. A mismatch could mean payload,
slip or noise; the observer cannot tell which.

**M12 — Reject stale commands.** The [standalone runtime](runtime.md)
checks timestamps, sequence, support, solver status and torque limits.
A command expires after five 2 ms ticks or 10 ms of elapsed wall time.
The native gate latches zero output on a fault. This was a simulation
runtime experiment, not a hardware safety system or a ROS 2 deployment.

**M13 — Learn from a teacher.** An [8–16–2 network](math/M13.md) learned
to imitate the observer from recorded examples. On held-out pushes,
mean horizontal position error was 0.944 mm with fixed feedback,
0.810 mm with the network and 0.539 mm with the observer. The teacher
still won. This was supervised learning, unlike the reward-driven PPO
experiment below.

**M14 — Recheck the baseline.** The [440-trial CPU revalidation](BENCHMARKS.md#m14-cpu-revalidation)
produced 384 completions, 40 required safety stops and 16 unexpected
failures. Those were baseline control trials, not pitches. The observer,
native gate and supervised network were separate experiments, not three
extra controllers running inside the batting demo.

## M15–M17: a ball to track and a bat that can fall

**M15 — Isolate impact.** A [passive pivot fixture](math/M15.md) swung
a bat independently of the standing robot. A free sphere and five bat
sections let MuJoCo determine contact and rebound. Halving the physics
step changed exit speed even when every collision was detected. That
lesson becomes important at 60 feet.

**M16 — Predict the crossing.** A six-state ballistic Kalman filter
estimates position and velocity from noisy 3D samples. It predicts
gravity's effect, rejects unlikely measurements and carries uncertainty
into the crossing time and location. A separate stereo implementation
uses an extended filter for pixel measurements. On [50 paired pitches](BENCHMARKS.md#m16-pitch-tracking),
the 3D filter's crossing-position RMSE rose from 28.3 to 39.2 mm with
dropouts and outliers. These are tracking tests, not hit rates.

**M17 — Make the grip physical.** Both hands share a 0.90 kg free bat.
The [coupled IK solve](math/M17.md) coordinates 14 arm joints and six
relative-pose constraints. The upper hand travels farther when the bat
turns, so the solver accounts for the velocity due to the offset between
hands. In the plant, four spring-loaded finger banks hold the handle by
friction, not a weld. Opening the grippers dropped the bat 44 cm in
0.3 s. These are custom simulated grippers, not stock G1 hands.

## M18–M20: from the tee to a moving pitch

**M18 — Establish a real strike.** A narrow tee supports only the ball.
The controller winds up, swings and recovers. Contact counts when MuJoCo
reports a barrel collision, not when the trajectory reaches a scheduled
time. The first [tee trial](experiments/m18/summary.json) produced a
0.438 m/s exit.

**M19 — Choose when to swing.** For the learning study the 145 g ball
starts **1.2 m** from the interception plane. It rises and descends
under gravity without drag or spin. Every 10 ms the planner gets a
noisy position, not the true launch velocity or destination. It compares
three possible crossings, checks uncertainty, height and arm feasibility,
then commits or declines. Physics advances in 1 ms steps.

**M20 — Keep both feet loaded.** MPC plans balance while the whole-body
controller coordinates the arms, waist, hips, knees and ankles. A virtual
barrel frame on the controller's hand model supplies a tracking target;
it has no physical connection to the free bat. Losing any foot corner
stops the trial. On one pitch the left foot lost contact just 0.548 s
after launch, before the robot had even started its forward stroke.

![Two synchronized MuJoCo views of the robot winding up, striking the ball and recovering](experiments/robobatter/stroke.gif)

*Figure 1. The repaired foot-contact case, validation seed 20033, with
model predictive control (MPC) alone. Both cameras show the same simulation.
Playback slows to one-tenth speed from 0.90 to 1.05 seconds. The close-up
shows the barrel meeting the ball at about 0.964 seconds.*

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

## M21: what the PPO policy actually controls

Instead of asking a network to command 29 motors 100 times a second,
we asked a smaller question: **given the first 140 ms of a lob, how
would you adjust a feasible swing?** The [Gymnasium environment](../src/humanoid_wbc/tasks/batting_rl.py)
accepts one action, simulates the remaining 2.76 seconds, then returns
one reward and ends the episode. This is a contextual bandit: the policy
gets no second chance after it sees the ball descend.

### What the network sees

| Observation at decision time | Values | Source |
|---|---:|---|
| Joint positions and rates | 58 | 29 encoders and their rates |
| Base orientation and linear velocity | 7 | M8 filter, quaternion plus three velocities |
| Contact flags | 2 | One per foot |
| Ball position, velocity and marginal standard deviations | 12 | M16 tracker |
| Barrel pose, linear velocity and angular velocity | 13 | Hand kinematics and assumed grip |
| Time to crossing and phase flag | 2 | Forecast and controller clock |

Those **94 inputs** contain neither the future landing point nor the
true bat pose. A slipping handle makes the inferred barrel pose wrong.
The phase flag is always ready at this decision, so it adds no useful
variation in this experiment.

### What it can change

The actor proposes five numbers. Each is clipped to the interval from
−1 to +1 and scaled into physical units. The table compares the allowed
change with what the final checkpoint actually proposed on the
[24 held-out pitches](experiments/robobatter/trials.json), including the
two where the planner never committed.

| Correction | Allowed magnitude | Observed proposal range |
|---|---:|---:|
| Contact timing | 8 ms | −0.820 to −0.786 ms |
| Sideways shift | 4 mm | +0.026 to +0.028 mm |
| Stroke angle | 3 milliradians | +0.239 to +0.253 milliradians |
| Swing duration | 15 ms | −1.222 to −1.173 ms |
| Waist yaw scale | 0.02 | +0.000218 to +0.000225 |

Timing and duration interact. The planner places contact 55% of the
way through the forward stroke. If the policy shortens the stroke by
1.2 ms, that already moves impact 0.66 ms earlier. To request contact
0.8 ms earlier overall, the controller starts just 0.14 ms earlier.
It also clips the total sideways target to 12 mm in either direction
and the contact angle to 0.05–0.07 rad.

The controller checks the adjusted plan again. If it's infeasible, the
original plan stands. If the planner declines the pitch, the network
can't force a swing. That's why the first failure was out of reach of
reinforcement learning.

### How it learns

Stable-Baselines3 trains an **actor** and a **critic** on CPU. Each has
two 64-unit hidden layers with tanh activations. The actor outputs five
Gaussian means, with learned log standard deviations for exploration.
The critic predicts one expected reward. Training samples actions;
evaluation uses the deterministic mean. The critic never drives a joint.

With one decision, the advantage is the final reward minus the critic's
prediction. PPO compares how likely the sampled action is under the new
and previous policies. Its clipped objective limits the incentive to
increase the probability of a good action beyond 1.2 times its old value
or decrease that of a bad one below 0.8 times its old value. **That clip
is not a safety limit.** The separate action bounds, feasibility checks
and constrained torque solve still matter.

The [reward](../src/humanoid_wbc/tasks/batting_rl.py) gives two points
for active contact and one each for a fair landing and recovery. It
adds forward exit speed and subtracts absolute sideways speed. A 10 ms
timing error or 1 mm grip error each costs 0.1 point. Other costs cover
foot slip, effort, command changes, action size, misses, failed trials
and unsafe events. A high reward is not the same as passing the trial.

The run used seed 210, learning rate 0.0003, four complete pitches per
batch and three optimization epochs per batch. The [eight-episode pilot](experiments/m21/learning.json)
passed seven training pitches, but MPC and restored PPO both passed
only [two of three validation pitches](experiments/m21/validation.json).
That verified the training and reload path, not convergence.

## M22: how a pitch gets harder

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

At four pitches per moving level, the revised run made only **seven
PPO updates**. A promotion means the controller and policy together met
the gate. It doesn't tell us whether the policy helped.

## M23: coaching happens between runs

The [offline coach](../src/humanoid_wbc/tasks/coach.py) reads failure
counts and checkpoint histories. A fixed strategy keeps the latest
checkpoint. After a failed promotion the diagnostic strategy can retry
the preceding one. Both scored 2/2 on the same new Level 3 validation
pair. A [structured proposal](experiments/m23/coach-agent.json) with
four extra training episodes also tied. A proposal can select an existing
checkpoint, an allowed level and 0, 4 or 8 CPU episodes. It cannot change
the safety limits or send commands to the motors.

## M24: compare controllers on the same pitches

The [original six-pitch pilot](BENCHMARKS.md#m18m24-batting) gave fixed
timing 4/6 passes and each adaptive controller 5/6. In the larger
follow-up, each controller faced the same 24 pitches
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

## The 60-foot swing: same timing, different load

The opening replay comes from a separate [cross-plate simulation](../src/humanoid_wbc/simulation/at_bat.py).
The machine releases the center of the ball **60 ft (18.288 m) from
the crossing plane over home plate**, at a height of 1.80 m. That is
a release-to-plane measurement. [MLB's 60 ft 6 in](https://www.mlb.com/glossary/rules/field-dimensions)
is from the pitching rubber to the back point of home plate, not the
distance a released ball must travel.

The ball has 450 ms to reach the plane. It starts at 40.64 m/s toward
the batter and 0.407 m/s upward, aiming for 0.99 m under gravity. The
machine holds the ball only before release. No force steers it in flight,
and no script assigns the rebound. There is no aerodynamic drag or
Magnus force. That simplification is especially significant for a light
practice ball.

The upright stroke above puts the bat's weight almost directly over the
hands. Turn the bat sideways and gravity now tries to pry it out of the
grip. For this demonstration the controller estimates the opposing loads
at the two hands from the bat's mass and center of mass. The simulated
finger springs are stiffer (9,000 instead of 1,800 N/m in the lob study). The bat still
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
| High finish | +13° | +93° | +95° | 1.56 m |

*Measured at camera seed 0. The pelvis crossed zero yaw 96 ms before the
torso. The bat swept 190° in the overhead view, not 190° at a single joint.*

The swing is already underway when the machine releases the ball at
2.375 s. A ballistic Kalman filter gets noisy positions every 10 ms.
After 200 ms of flight, it estimates when the ball will cross the plate.
If the timing uncertainty is below 25 ms (one standard deviation), the
controller blends in at most 4 ms of correction over 220 ms. Otherwise
the original timing stands. The robot uses simulator joint and base state;
the ball tracker is not a robot state estimator.

At that speed the ball travels 40.64 mm in one ordinary simulation tick,
more than its 36.6 mm radius. From 5 ms before the planned crossing to
10 ms after, the simulation takes **10 microsecond steps**. It checks
barrel contact, arm limits, foot support and pad forces inside those steps.
The torque controller still runs at 100 Hz. For the practice ball,
forward exit speed was 14.71, 14.45 and 14.77 m/s at 10, 5 and 2.5
microseconds respectively. These are numerical sensitivity checks, not
a measured restitution model.

| Same release, same camera seed | [20 g practice ball](experiments/robobatter/at-bat.json) | [145 g baseball](experiments/robobatter/at-bat-regulation.json) |
|---|---:|---:|
| First barrel contact | 2.82526 s | 2.82526 s |
| Forward barrel velocity | 2.05 m/s | 2.05 m/s |
| Minimum normal load on either grip | 44.45 N | 0 N |
| Forward ball exit | 14.71 m/s | Stopped before separation |
| Outcome | Fair, recovered | Grip lost |

At equal launch speed, the heavier ball brings **7.25 times the
momentum**. The grip guard stopped that trial 80 microseconds after
first contact. The bat got there on time; better timing alone wouldn't
explain away that failure.

The practice ball landed 8.87 m upfield between the foul lines. All
eight foot corners stayed in contact, peak sampled slip was 0.95 mm
and the robot settled 2.58 s after impact. Peak commanded torque reached
95% of one motor's limit.

Camera seeds 0–7 all produced fair returns and recovery **on the same
machine pitch**. This tests sensitivity to measurement noise, not a range
of pitches. The planted feet rule out a stride or rear-foot pivot. This
is a model-based practice swing, not a learned result or part of the
24-pitch comparison. The slow-lob policy has not been trained or evaluated
on this flight time, swing geometry or impact load.

## Reproduce the study

From the repository root, run the practice swing or the regulation-mass
stress case. Press **L** to see all 60 feet, **Z** for overhead, **P**
to pause and **R** to reset. The stress case is expected to stop at
grip loss. Append `--trial 1` to change the camera noise. Use `python`
instead of `mjpython` on Linux.

```sh
uv run --frozen mjpython -m humanoid_wbc.simulation.viewer --task at-bat
uv run --frozen mjpython -m humanoid_wbc.simulation.viewer --task at-bat --regulation-ball
```

Replay either repaired **slow lob** without training:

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
