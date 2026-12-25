# RoboBatter: 60 feet, 450 milliseconds, two hands

![A simulated Unitree G1 hits a 20 g practice ball launched from 60 feet away. Field, overhead and full-lane cameras show the same swing.](experiments/robobatter/at-bat.gif)

*Watch the ring in the bottom view. The machine fires a **20 g practice
ball at 90.9 mph**. The G1 turns the bat through 190°, sends the ball
8.87 m upfield and recovers without stepping.*

**Goal:** Get a simulated Unitree G1 to hit a pitch with both hands,
keep the bat and stay on its feet. With a 145 g baseball, the G1 made
contact at the same instant as in the video, then lost its grip.

On **128 unseen slow lobs** with the heavier ball, predicting when and
where to swing produced **112 controlled returns (87.5%)**, up from 92
with fixed timing. A learned correction to the whole-body swing didn't
change a single pass or failure.

## The 60-foot swing: same timing, different load

The G1 is already turning when the machine fires. In **450 ms** the ball
travels 60 feet to the crossing plane over home plate. The hips turn
through center 96 ms before the torso. The barrel drops from 1.55 m to
0.99 m, then rises in the follow-through.

Early tests with a pivoting bat showed that the simulation step changed
the rebound speed. At 40.64 m/s, the ball travels farther than its radius
in one millisecond. Around impact, MuJoCo takes **10 microsecond steps**.

![Left and right grip forces for the 20 g and 145 g balls. The heavier ball unloads the right gripper 80 microseconds after impact.](experiments/robobatter/impact-loads.png)

*At the end of the red traces, the left hand still squeezes with 703 N.
The right reads zero. The safety check stops the trial there.*

The [145 g baseball](experiments/robobatter/at-bat-regulation.json) carries
7.25 times the momentum of the [practice ball](experiments/robobatter/at-bat.json).
The right grip failed **80 microseconds after contact**. The light ball
landed fair in eight repeats of one pitch with different camera noise.
Flight excludes drag and spin forces.

## How do you know the robot is holding the bat?

Open its hands.

![Close-up of the grippers releasing the free bat alongside a full-body view](experiments/robobatter/grip-release.gif)

*The 0.90 kg bat drops 44.3 cm in 300 ms. Free fall predicts 44.1 cm.*

Spring-loaded pads on two custom grippers hold the bat by friction.
An inverse kinematics solver coordinates 14 arm joints to keep the
hands 13 cm apart. Neither wrist is welded to the handle.

The G1's pelvis is free, too. Every 10 ms a [whole-body quadratic
program](math/M4.md) solves for accelerations, **29 motor torques** and
forces at eight foot corners under friction and motor limits. Only the
torques go to the robot. Model predictive control (MPC) looks 0.8 seconds
ahead to plan how to shift pressure between the feet without stepping.

Before batting, I tested gravity compensation, reaching, push recovery
and a stale-command watchdog, checked C++ against Python and
[reran 440 control trials](BENCHMARKS.md#m14-cpu-revalidation).
A disturbance observer beat the network trained to imitate it on
unseen pushes. Would learning help more with a moving target?

## Two filters, two questions

**Where will the ball be?** A ballistic Kalman filter updates position
and velocity from noisy 3D observations every 10 ms. After 200 ms, its
crossing forecast shifted the opening swing by **0.712 ms** out of an
allowed 4 ms.

**Where is the robot?** A contact-aided [error-state extended Kalman
filter (EKF)](math/eskf.md) combines gyroscope and accelerometer readings
with joint encoders. A planted foot gives it a reference to correct drift.
The learned policy uses that estimate. The batting torque controller
still reads the simulated robot state directly.

On one lob, a noisy estimate prompted a 12 mm sideways reach that lifted
a corner of the left foot. Aiming at the point in the uncertainty range
nearest the centerline cut that reach to 2 mm.

![The repaired slow-lob swing from two angles, with contact at 0.964 seconds](experiments/robobatter/stroke.gif)

![Normal load on each foot from windup through recovery on that same lob](experiments/robobatter/support.png)

*The two feet share the load unevenly. The controller checks each corner
separately because total force can hide a lifted edge.*

## What did PPO learn?

The 60-foot swing uses no network. For training, the G1 uses a shorter
stroke against 145 g balls lobbed from 1.2 m away. After watching a lob
for 140 ms, a policy trained with
**proximal policy optimization (PPO)** gets one chance to adjust the plan.

![94 sensor features feed a PPO actor once per lob. A feasibility check separates its five proposed adjustments from the 100 Hz torque controller.](experiments/robobatter/control-loop.png)

The actor reads **94 values** describing the joints, base, feet, ball,
estimated barrel pose and motion, timing and uncertainty. It proposes
five changes. The planner can reject an infeasible change, and the
network can't force a swing.

The critic predicts the final reward. Both networks have two 64-unit
hidden layers. Active contact earns two points, a fair landing and
recovery one each. Forward speed helps; timing error, slip and unsafe
motion cost points. PPO makes adjustments that beat the critic's
prediction more likely, but clips the incentive for large policy changes.

![Mean PPO changes as a percentage of their limits for timing, lateral shift, angle, duration and waist rotation](experiments/robobatter/ppo-offsets.png)

*The actor mostly asked for a slightly earlier, shorter stroke. Its timing
adjustment varied by only 0.039 ms across all 128 pitches.*

After a tee test, training progressed from centered lobs to missing camera
frames and changes in bat mass and friction. An offline coach reviewed
failures between runs. The controller and policy passed all 28 curriculum
checks, but PPO had trained on only 28 lobs with one training seed.

## Four controllers, 128 unseen pitches

Each column is one lob (1.14–1.38 m/s horizontally), repeated with the
same sensor noise. A pass required an active forward hit, continuous
grip, no safety stop and 100 ms settled back in the ready pose.
Every pass also landed in the target.

![Each column represents the same pitch across four controllers, sorted by speed. Grip losses cluster on slower lobs and declines on faster ones.](experiments/robobatter/scorecard.png)

| Controller | Active hits | Controlled returns | Pass rate |
|---|---:|---:|---:|
| Fixed timing | 128 | 92 | 71.9% |
| Predictive aiming | 112 | **112** | **87.5%** |
| Predictive + whole-body MPC | 107 | 107 | 83.6% |
| Same controller + PPO | 107 | 107 | 83.6% |

Prediction saved **36 slower pitches** where fixed timing lost the grip,
but declined 16 faster ones. On the 112 pitches both hit, mean timing
error fell from 51.4 to 10.0 ms. Both MPC variants stopped on the same
five additional pitches when a foot corner lifted during windup.

![Fixed timing and MPC with PPO both send the same slow pitch into the target. Only the fixed swing loses grip.](experiments/robobatter/paired-contact.gif)

*An [earlier test pitch](experiments/robobatter/trials.json), slowed to
1/20 speed. Both shots land fair. Watch the left force bar hit zero.*

![First landings after active hits. Crosses show grip failures, including many inside the shaded target.](experiments/robobatter/landings.png)

**29 of the 36 lost grips still put the ball in the target.** A camera
pointed downfield would have counted them as successes. The next hurdle
for the 60-foot swing is keeping both hands loaded through the impact
of a regulation-mass ball.

[Technical notes and reproduction](ROBOBATTER_TECHNICAL.md) ·
[All 512 trials](experiments/robobatter/study-128.json) ·
[Evaluation inspiration: Pioneer's badminton study](https://pioneerhumanoid.ca/blog/badminton-bimanual-rl/)
