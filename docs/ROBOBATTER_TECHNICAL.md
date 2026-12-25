# RoboBatter: technical notes and reproduction

[Five-minute article](ROBOBATTER.md) ·
[PPO architecture and reward](#m21-what-the-ppo-policy-actually-controls) ·
[Matched evaluation](#m24-compare-controllers-on-the-same-pitches) ·
[PPO aim selection](#a-second-ppo-experiment-choose-where-to-aim) ·
[60-foot impact](#the-60-foot-swing-same-timing-different-load) ·
[Reproduction commands](#reproduce-the-study)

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
world yaw. This estimator supplies features to the original residual
policy, not the later aim selector. The batting torque controller
itself reads simulator robot state.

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

![The G1 opens its fingers and the free bat drops, with separate views of the whole body and handle](experiments/robobatter/grip-release.gif)

*Open both hands at 400 ms. The upward force falls to zero, and the
bat drops 44.3 cm over the next 300 ms. Free fall predicts 44.1 cm.
This [release test](../tests/integration/test_grip.py) runs at 1/8 speed.*

In a separate [six-second hold and reposition](experiments/m17/summary.json),
the left hand supported 3.90 N vertically and the right 4.93 N on average.
Together they carried 8.83 N, the weight of the bat. The hands stayed
130 mm apart to within 0.03 mm. **Upward force** supports the weight;
**normal force** squeezes the handle. A grip can lose the latter before
the bat has visibly moved.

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

In the [held-out generator](../src/humanoid_wbc/tasks/curriculum.py),
the intended crossing is 1.495–1.605 m high and up to 22.5 mm off
center. The [synthetic camera](../src/humanoid_wbc/simulation/ball_sensor.py)
adds 10 mm standard deviation per axis, a 300 mm outlier at 60 ms and
missing frames at 80 and 90 ms. Other frames after 60 ms have a 10%
dropout probability. The robot has to decide whether the lateral
offset is real when the noise is nearly as large as the correction.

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

![The original PPO actor sees 94 features at 140 ms and proposes five offsets. The planner checks feasibility before applying them.](experiments/robobatter/control-loop.png)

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
−1 to +1 and scaled into physical units. Here is what the last checkpoint
proposed on [all 128 lobs](experiments/robobatter/study-128.json), including
the 16 where the planner never committed.

| Correction | Allowed magnitude | Observed proposal range |
|---|---:|---:|
| Contact timing | 8 ms | −0.820 to −0.781 ms |
| Sideways shift | 4 mm | +0.026 to +0.028 mm |
| Stroke angle | 3 milliradians | +0.237 to +0.254 milliradians |
| Swing duration | 15 ms | −1.224 to −1.160 ms |
| Waist yaw scale | 0.02 | +0.000218 to +0.000225 |

![Mean PPO proposals use 10 percent of the timing range, 8 percent each for angle and duration, and about 1 percent or less on the other axes](experiments/robobatter/ppo-offsets.png)

*The policy consistently asks for a slightly earlier, shorter stroke.
Across pitches, its timing proposal varies by only 0.039 ms, less than
one twenty-fifth of a physics step. A constant correction would be a
useful baseline for the next training run.*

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

| Training setting | Value |
|---|---|
| Actor / critic | 94 → 64 → 64 → 5 / 94 → 64 → 64 → 1 |
| Trainable parameters | 10,570 actor (including five log standard deviations), 10,305 critic |
| Optimizer | Adam, learning rate 0.0003, gradient norm clipped at 0.5 |
| PPO | Ratio clip 0.2, value loss weight 0.5, entropy weight 0, discount 1 |
| Batch | Four complete lobs, one minibatch per epoch, three epochs |
| Curriculum budget | Seed 210, 28 training lobs, seven batches, 21 optimizer steps |

With one decision, the advantage is the final reward minus the critic's
prediction. PPO compares how likely the sampled action is under the new
and previous policies. Its clipped objective limits the incentive to
increase the probability of a good action beyond 1.2 times its old value
or decrease that of a bad one below 0.8 times its old value. **That clip
is not a safety limit.** The separate action bounds, feasibility checks
and constrained torque solve still matter.

### What earns a reward

The [environment](../src/humanoid_wbc/tasks/batting_rl.py) scores the
whole trial once. It does not pay the robot each millisecond for
remaining in contact.

| Event or measurement | Points per trial |
|---|---:|
| Barrel contact with an active swing | +2 |
| Fair landing; recovery | +1 each |
| Forward velocity; absolute sideways velocity | +1 and −1 per m/s respectively |
| Absolute timing error | −0.01 per ms |
| Peak positional grip error; peak foot slip | −0.10 and −0.05 per mm respectively |
| Mean squared normalized torque and change in torque | −1 times each mean |
| Mean squared action as a fraction of its bounds | −0.02 times the mean |
| Swing without contact; failed trial | −1 and −2 respectively |
| Fall, joint violation, torque violation, self-contact | −3 for each recorded flag |

The penalties stack. Missing by 10 ms costs as much as 1 mm of grip
error. Neither trades away a safety check: the pass decision is computed
separately. Conversely, a declined pitch can still contribute velocity
to the reward if it bounces off a stationary bat. That is one reason
to evaluate active strokes rather than rank policies by reward alone.

The separate [eight-episode pilot](experiments/m21/learning.json)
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

After the [tee prerequisite](experiments/robobatter/tee.json), the
[training log](experiments/robobatter/learning.json) shows where the
controller still struggled during exploration.

| Level | New variation | Training passes | Mean reward | Validation passes |
|---|---|---:|---:|---:|
| 2 | Centered, 1.25 m/s | 4/4 | 4.21 | 4/4 |
| 3 | Height 1.52–1.58 m | 3/4 | 2.66 | 4/4 |
| 4 | Speed 1.18–1.32 m/s | 3/4 | 2.75 | 4/4 |
| 5 | Up to 15 mm sideways | 4/4 | 4.15 | 4/4 |
| 6 | Missing frames and outlier | 4/4 | 4.07 | 4/4 |
| 7 | Bat mass ±5%, pad friction ±15% | 3/4 | 2.43 | 4/4 |
| 8 | Wider height and lateral ranges | 4/4 | 3.86 | 4/4 |

That is **25/28 training passes and 28/28 validation passes**. Each
row changes the pitch distribution, so the reward column is not a
learning curve. Four validation pitches are enough to advance, not
enough to claim mastery. The gate also tests the whole controller,
not the network in isolation.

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

The [six-pitch pilot](BENCHMARKS.md#m18m24-batting) gave fixed timing
4/6 passes and each adaptive controller 5/6. The [next 24 pitches](experiments/robobatter/summary.json)
gave them 17/24 and 22/24 respectively. The tie between the three
adaptive controllers didn't hold up on a larger sample.

For the first large comparison, I kept the last curriculum checkpoint and ran
**128 new pitches through four controllers**. Seeds 40200–40327 do not
overlap the earlier evaluations. The two speed bands sit on either side
of the training range. Every controller got the same pitch parameters
and sensor noise for a given seed. None of the previous trials count
toward these 128.

| Controller | What changes |
|---|---|
| Fixed timing | Always aim for contact at 920 ms, on the centerline. |
| Predictive | Use the tracker to choose contact time, angle and lateral target, or decline. |
| MPC | Keep that planner, add predictive balance and coordinated barrel, waist and leg targets. |
| MPC + PPO | Keep the MPC controller and add one learned five-number adjustment. |

All four use torque control. Only the last pair isolates the contribution
of the network. The difference between predictive and MPC cannot be
attributed to the balance algorithm alone.

**Contact** means the barrel hit during an active stroke. **Fair** means
the first landing was within the experiment's target rectangle, 0.46–2 m
forward in world coordinates and within 0.25 m of center. **Pass**
requires an active forward hit, positive grip force at both hands, grip
errors within 5 mm and 0.05 rad, no safety stop and at least 100 ms
settled in the ready pose. The [scorer](../src/humanoid_wbc/tasks/batting.py)
tracks fair landings separately. Every pass in this sample also landed fair.

| Out of 128 pitches | Active contact | Fair | Pass | Pass rate | 95% Wilson interval |
|---|---:|---:|---:|---:|---:|
| Fixed timing | 128 | 121 | 92 | 71.9% | 63.5–78.9% |
| Predictive | 112 | 112 | 112 | **87.5%** | 80.7–92.2% |
| MPC | 107 | 107 | 107 | 83.6% | 76.2–89.0% |
| MPC + PPO | 107 | 107 | 107 | 83.6% | 76.2–89.0% |

*Each interval describes one controller on the sampled pitch distribution,
not the difference between controllers. There are 512 simulations but
only 128 independent pitch draws and one training seed.*

### Where the extra 20 returns came from

| Incoming speed | Pitches | Fixed timing | Predictive | MPC | MPC + PPO |
|---|---:|---:|---:|---:|---:|
| 1.14–1.18 m/s | 57 | 21 | **57** | 52 | 52 |
| 1.32–1.38 m/s | 71 | **71** | 55 | 55 | 55 |

The fixed swing was timed for the faster group. It passed all 71 of
those pitches but lost the grip on **36 of the 57 slower ones**.
Prediction recovered all 36 and gave up 16 faster pitches by not
swinging. The other 76 passed both ways. That's a net gain of **20
returns, or 15.6 percentage points**. The overall score depends on how
often the machine throws each kind of lob.

The MPC variants each lost another five returns. In all five PPO
trials, one of the left foot's four contact points lifted **601–642 ms**
after launch, during windup. For example, on seed 40242 the fixed swing
lost grip, predictive passed, and both MPC versions stopped at 623 ms.
The most complicated controller wasn't the best one for this task.

### What happened after contact

![First landings after active hits for fixed timing, predictive and MPC with PPO, marking lost grips as crosses](experiments/robobatter/landings.png)

*One mark per active hit. The shaded target extends to 2 m; the view
ends at 1.3 m to show the spread. The coordinates are measured from
the world origin, not from the point of impact. Declined pitches and
pre-contact stops have no active hit to plot.*

**29 of the 36 lost grips still put the ball in the target.** In every
one of the 36, a hand's normal force fell to zero. Even the largest
sampled grip position error was only 1.72 mm, well below the 5 mm
limit. Conversely, eight of the 16 pitches PPO's planner declined
touched the stationary barrel. Counting collisions would reward the
robot for standing still.

| Controller | Mean absolute timing error | Mean forward exit | Mean bat tracking RMSE |
|---|---:|---:|---:|
| Fixed timing | 47.66 ms | 0.731 m/s | 2.39 mm |
| Predictive | 10.01 ms | 0.493 m/s | 2.22 mm |
| MPC | 10.18 ms | 0.487 m/s | 2.29 mm |
| MPC + PPO | 10.14 ms | 0.493 m/s | 2.29 mm |

Timing and forward speed average only active hits. Timing is measured
against the planner's forecast, not against a perfect strike. On just
the **112 pitches both fixed and predictive hit**, mean absolute error
fell from 51.43 to 10.01 ms. Bat tracking averages each trial's
root-mean-square position error, including partial trials.

Across [all 512 runs](experiments/robobatter/study-128.json), the
scorer recorded no falls, joint-limit violations or torque violations.
There were 33 controller calls over 10 ms out of 146,214 measured
calls. Four batches ran concurrently; this is not a real-time guarantee.

**Did PPO help?** It changed the forward exit speed slightly but
reproduced the same 107 passes, 16 declines and five support stops on
exactly the same pitches as MPC alone. None of its proposed corrections
was flagged as rejected. That doesn't mean every proposal ran: without
a committed swing, there's nothing to adjust.

## A second PPO experiment: choose where to aim

The first policy barely changed its mind between pitches. In this
[follow-up](../src/humanoid_wbc/tasks/batting_aim.py) the actor chooses
one of three absolute lateral targets **at the moment the planner
commits**. It cannot change the timing, command a torque, override a
decline or bypass the original feasibility check. If a proposed aim is
infeasible, the original plan stands. The [simulation](../src/humanoid_wbc/simulation/batting.py)
still checks the grip, arm limits and support.

### Separating the stroke from the network

| Controller | Windup / forward stroke | Lateral target |
|---|---|---|
| Original MPC | 290 / 650 ms | Nearest edge of the forecast's one-sigma interval to zero, capped at 12 mm either way |
| Compact MPC | 260 / 500 ms | Same continuous rule, using the new commitment time |
| Fixed aim | Compact | Always −8, 0 or +8 mm, evaluated separately |
| Nearest forecast | Compact | Round the predicted crossing to the nearest of those three targets |
| Uncertainty rule | Compact | Round the continuous rule to the same three targets |
| PPO | Compact | Actor's most likely target from the same three |

The compact swing keeps MPC balance, the two-hand reference and the
whole-body torque solve. It removes the extra barrel tracking objective
and scripted waist and leg targets. The shorter stroke also changes
how many camera frames the planner can use before committing. Comparing
original and compact MPC measures these changes together. **Only the
last four rows share the same stroke and the same three choices.**

### Training without showing the answer

The synthetic camera and physics randomization are the same as in the
earlier lob study. I drew 1,024 training pitches (seeds 5000–6023,
1.18–1.32 m/s) and reserved 512 new pitches (42000–42511, 1.14–1.18
or 1.32–1.38 m/s). The test speeds lie outside the training range.
Those are horizontal speeds, not the ball's total speed at impact.
Bat mass varies by ±5% and pad friction by ±15%.

For each pitch with a feasible plan, MuJoCo runs all three choices
from the same initial conditions with the same camera noise. The code
checks that the three actor inputs match exactly before the choice.
That lets training reuse a simulated outcome without rerunning the
physics. Each episode samples one training pitch with replacement.
The actor sees **only** predicted lateral position, lateral velocity
and lateral crossing uncertainty, divided by 20 mm, 40 mm/s and 15 mm
respectively. It never sees the seed, true landing or other actions'
rewards. A declined pitch offers no choice and is skipped in training,
but counts as a failure in the reported rates.

| CPU training setting | Value |
|---|---|
| Actor / critic | Separate tanh networks, 3 → 16 → 16 → 3 logits / 1 value |
| Optimizer | Adam, learning rate 0.001, PPO clip 0.2, discount 1 |
| Updates | 256 decisions per rollout, 64 per minibatch, four epochs |
| Budget | 32,768 sampled decisions per policy, seeds 210, 211 and 212 |
| Reward | −1 for failure; otherwise 1 at center, falling linearly to 0 at 25 cm |

**Controlled return** requires the earlier pass criteria, an active hit,
a fair landing and no recorded fall, joint or torque violation or
self-contact. **Centered** additionally requires the first landing
within 5 cm of the centerline, inclusive. Both use all pitches as the
denominator. The median absolute lateral miss uses controlled returns
only, so it can look better when a controller fails more often.

The test bank is shared, not three independent sets of 512 pitches.
The summary reports 95% Wilson intervals for individual rates and
percentile intervals for paired differences (10,000 bootstrap samples
of whole pitches, seed 24). A win means only PPO met that criterion;
a loss means only its comparator did. The intervals describe pitch
sampling for a fixed policy, not training variability or simultaneous
coverage across comparisons.

### Placement and recovery on 512 unseen pitches

The [per-pitch log](experiments/robobatter/aim-512.json) contains 267
slower and 245 faster lobs. The [summary](experiments/robobatter/aim-summary.json)
includes the training scores, all three fixed actions and all three
training seeds. The compact planner declined four pitches, leaving
508 decisions. None of the chosen corrections was rejected.

| Method | Active hits | Controlled | Centered | Median miss | Declines / support stops / grip losses / outside target |
|---|---:|---:|---:|---:|---:|
| Original MPC | 448 | 446 | 153 | 70.9 mm | 55 / 9 / 2 / 0 |
| Compact MPC | 483 | 473 | 183 | 64.4 mm | 4 / 34 / 1 / 0 |
| Fixed −8 mm | 475 | 467 | 128 | 92.6 mm | 4 / 33 / 8 / 0 |
| Fixed center | 508 | **500** | 138 | 88.6 mm | 4 / 6 / 2 / 0 |
| Fixed +8 mm | 508 | 491 | 135 | 86.2 mm | 4 / 15 / 1 / 1 |
| Nearest forecast | 491 | 481 | 196 | 62.2 mm | 4 / 27 / 0 / 0 |
| Uncertainty rule | 503 | 493 | 175 | 70.3 mm | 4 / 14 / 1 / 0 |
| PPO 210 | 494 | 483 | 212 | 57.7 mm | 4 / 24 / 1 / 0 |
| PPO 211 | 492 | 481 | 206 | 58.4 mm | 4 / 26 / 1 / 0 |
| PPO 212 | 492 | 482 | **216** | **56.2 mm** | 4 / 26 / 0 / 0 |

There were no recorded falls, joint-limit violations, torque violations
or self-contacts. That **does not** mean zero support stops. Those end
the trial as soon as a foot corner lifts, before a fall can play out.

Seed 210 chose −8 / 0 / +8 mm **175 / 146 / 187** times. It centered
98 pitches that fixed center did not, but lost 24 that fixed center
centered: **+14.5 percentage points** (paired 95% interval +10.5 to
+18.6). On controlled returns it gained three and lost 20, all 20 to
foot contact: **−3.3 points** (−5.3 to −1.6). Among the 480 returns
both completed, PPO landed closer 290 times, farther 46 times and at
the same distance 144 times. The two medians on that common subset
were 57.5 and 88.6 mm.

The stronger placement baseline is **nearest forecast**. PPO 210 gained
34 centered shots and lost 18, a difference of **+3.1 points** (+0.4
to +5.9). For seeds 211 and 212 the differences were +2.0 (−0.8 to
+4.7) and +3.9 (+1.6 to +6.2). One interval includes zero. The
controlled-return differences against this rule were only 0–2 pitches,
and all three intervals include zero. This is evidence for better
placement than aiming straight ahead, not a general increase in hit rate.

On seed **42003**, all three policies chose −8 mm. Fixed center and
PPO hit at 1.029 s; the ball landed at −50.75 and +1.85 mm respectively.
On **42024**, fixed center returned the ball 29.8 mm off center, but
the same −8 mm choice lost support at 599 ms, before contact. These
examples illustrate both sides of the tradeoff.

## The 60-foot swing: same timing, different load

The [opening replay](ROBOBATTER.md) comes from a separate [cross-plate simulation](../src/humanoid_wbc/simulation/at_bat.py).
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

![Normal force on each hand during both impacts. Right grip reaches zero 80 microseconds after contact with the 145 g ball.](experiments/robobatter/impact-loads.png)

*Each point is one [10 µs simulation sample](experiments/robobatter/impact-loads.json).
At +80 µs the left hand still measures 703 N on the heavier ball's
trial, but the right reads zero. The red curves end because the guard
stops the simulation. These are simulated contact forces, not measured
hardware loads.*

The practice ball landed 8.87 m upfield between the foul lines. All
eight foot corners stayed in contact, peak sampled slip was 0.95 mm
and the robot settled 2.58 s after impact. The tracker accepted 46
observations and shifted the swing by just 0.712 ms. The controller
ran 625 torque solves and 157 MPC solves. Peak commanded torque reached
95% of one motor's limit, and the smallest joint-limit margin was
0.013 rad (0.75°).

Camera seeds 0–7 all produced fair returns and recovery **on the same
machine pitch**. This tests sensitivity to measurement noise, not a range
of pitches. The planted feet rule out a stride or rear-foot pivot. This
is a model-based practice swing, not a learned result or part of the
slow-lob comparisons. Neither policy has been trained or evaluated on
this flight time, swing geometry or impact load.

## What remains open

For slow lobs, neither policy can recover a swing the planner has already
declined. The compact action set does not test whether learning can choose
a better time to commit or cope with a moving base.

For the full swing, the immediate problem is the grip. The robot starts
with the bat in hand, cannot step, and uses simulated pads and springs
that haven't been calibrated on hardware. Returning the heavier ball
while keeping both hands loaded is still an open problem.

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

To train, compare, regenerate the earlier 24-pitch plots and watch the learned Level 3
policy, run each command after the previous one finishes. Only load
trusted local checkpoints.

```sh
uv run --frozen --extra batting python -m humanoid_wbc.tasks.batting_rl --curriculum --steps 4 --output artifacts/release
uv run --frozen --extra batting python -m humanoid_wbc.tasks.batting_benchmark --start-index 200 --count 128 --checkpoint artifacts/release/policy.zip --output artifacts/release/study-128
uv run --frozen --extra batting python -m humanoid_wbc.tasks.batting_benchmark --start-index 100 --count 24 --checkpoint artifacts/release/policy.zip --output artifacts/release/paired
uv run --frozen python -m humanoid_wbc.tasks.batting_figures artifacts/figures --trials artifacts/release/paired/trials.json
uv run --frozen --extra batting mjpython -m humanoid_wbc.simulation.viewer --task batting --validation-level 3 --trial 3 --checkpoint artifacts/release/level-3.zip
```

The 128-pitch command runs the same bank in one process. The published
[trial log](experiments/robobatter/study-128.json) combines four 32-pitch
batches starting at indices 200, 232, 264 and 296, in that order. Compare
outcomes by `seed` and `mode`, not wall-clock timings. The earlier
[24-pitch scorecard](experiments/robobatter/outcomes.png) uses indices 100–123.

To reproduce the **separate aim study**, use the commands below. The
first builds the training bank, saves all three checkpoints, then
evaluates them. Lower `--workers` on smaller machines. For a plumbing
check only, use `--train-count 8 --test-count 4 --steps 512` and a
different output directory. The smoke run is not a performance estimate.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --frozen --extra batting python -m humanoid_wbc.tasks.batting_aim --workers 6 --output artifacts/aim-study
uv run --frozen --extra batting python -m humanoid_wbc.tasks.batting_figures artifacts/figures --aim-summary artifacts/aim-study/summary.json
uv run --frozen --extra batting mjpython -m humanoid_wbc.simulation.viewer --task batting --aim --trial 3
uv run --frozen --extra batting mjpython -m humanoid_wbc.simulation.viewer --task batting --aim --trial 3 --checkpoint artifacts/aim-study/aim-210.zip
```

The viewers run the same pitch with fixed center and live PPO inference.
`--trial 0` is seed 42000; use 0–511 for the published set. A logged
`options` array is ordered −8, 0, +8 mm; `actions` contains zero-based
indices, not distances. A null observation means the planner never
committed. The single no-choice outcome is repeated in the three slots,
not counted as three pitches.

The evaluation design was inspired by [Pioneer's bimanual badminton
study](https://pioneerhumanoid.ca/blog/badminton-bimanual-rl/). Here the
hands cooperate on a single implement rather than choosing which arm
returns the shot. See the [controller notes](math/M18_M24.md) for the
trajectory equations and scoring details.
