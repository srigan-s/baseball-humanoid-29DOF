# RoboBatter: 60 feet, 450 milliseconds, two hands

![A simulated Unitree G1 hits a 20 g practice ball launched from 60 feet away. Field, overhead and full-lane cameras show the same swing.](experiments/robobatter/at-bat.gif)

*The G1 turns the bat through 190°, sends a **20 g practice ball**
8.87 m upfield and recovers without stepping. Launch speed: **90.9 mph**.*

**Goal:** Get a simulated Unitree G1 to hit a pitch with both hands,
keep its footing and steer the return down the middle. The full swing
above uses no network. I tested learned aim separately with a heavier
ball and a shorter swing.

On **512 unseen slow lobs**, the first PPO aim policy hit **96.5%**
and returned **94.3%** under control. It landed **212 within 5 cm**
of center versus **138** for fixed aim. That's 74 extra centered shots
at the cost of 17 fewer controlled returns overall.

## Two setups in MuJoCo

![Side views of the 18.288 m machine pitch and a 1.2 m training lob, with separate horizontal scales and a shared height scale.](experiments/robobatter/pitch-setup.png)

*Different horizontal scales, same gravity. Neither flight includes
drag or spin forces.*

The machine releases the ball 60 feet from home plate at 1.80 m.
In the learning experiment, a **145 g baseball** starts 1.2 m away.
I varied speed, height, sideways drift, bat mass and grip friction.
Each controller got the same pitch and camera noise.

## The 60-foot swing: same timing, different load

The G1 is already turning when the machine fires. The hips turn through
center 96 ms before the torso. The barrel drops from 1.55 m to 0.99 m,
then rises in the follow-through.

At 40.64 m/s the ball moves farther than its radius in one millisecond.
To resolve the collision, MuJoCo takes **10-microsecond steps**.

![Left and right grip forces for the 20 g and 145 g balls. The heavier ball unloads the right gripper 80 microseconds after impact.](experiments/robobatter/impact-loads.png)

*The left hand still squeezes with 703 N when the right reads zero.*

The [145 g baseball](experiments/robobatter/at-bat-regulation.json) carries
7.25 times the momentum of the [practice ball](experiments/robobatter/at-bat.json).
Both met the barrel at the same instant. The heavier ball triggered a
grip stop **80 microseconds later**. The light ball landed fair in
eight repeats with different camera noise.

## How do you know the robot is holding the bat?

![Close-up of the grippers releasing the free bat alongside a full-body view](experiments/robobatter/grip-release.gif)

*Open both hands. The 0.90 kg bat drops 44.3 cm in 300 ms.
Free fall predicts 44.1 cm.*

Spring-loaded pads on two custom grippers hold the bat by friction.
An inverse kinematics solver coordinates 14 arm joints to keep the
hands 13 cm apart. Neither wrist is welded to the handle.

The pelvis is free, too. Every 10 ms a [whole-body quadratic
program](math/M4.md) solves for accelerations, **29 motor torques** and
forces at eight foot corners under friction and motor limits. Only the
torques go to the robot. Model predictive control (MPC) looks 0.8 seconds
ahead to plan how to shift pressure between the feet without stepping.

Before batting, I checked C++ against Python and [reran 440 control
trials](BENCHMARKS.md#m14-cpu-revalidation). On unseen pushes, a
disturbance observer beat the network trained to imitate it.

## Two filters, two questions

**Where will the ball be?** A ballistic Kalman filter updates position
and velocity from noisy 3D observations every 10 ms. After 200 ms, its
crossing forecast shifted the opening swing by **0.712 ms** out of an
allowed 4 ms.

**Where is the robot?** A contact-aided [error-state extended Kalman
filter (EKF)](math/eskf.md) combines gyroscope and accelerometer readings
with joint encoders. A planted foot gives it a reference to correct drift.
The original policy used that estimate. The aim policy uses only the
ball tracker. The torque controller reads simulator robot state.

On one lob, a noisy estimate prompted a 12 mm sideways reach that lifted
a corner of the left foot. Aiming at the point in the uncertainty range
nearest the centerline cut that reach to 2 mm.

![The repaired slow-lob swing from two angles, with contact at 0.964 seconds](experiments/robobatter/stroke.gif)

![Normal load on each foot from windup through recovery on that same lob](experiments/robobatter/support.png)

*Total force can hide a lifted edge, so the controller checks each corner.*

## Four controllers, 128 unseen pitches

My original **proximal policy optimization (PPO)** network used 94
sensor features at 140 ms to adjust timing, reach, angle, duration and
waist rotation. After a tee test and 28 training lobs, it asked for
almost identical corrections. It couldn't override a declined swing.

I counted a return only if the robot hit forward, landed the ball in
the target, kept both grips, avoided safety stops and settled back in
its ready pose for 100 ms.

![Each column represents the same pitch across four controllers, sorted by speed. Grip losses cluster on slower lobs and declines on faster ones.](experiments/robobatter/scorecard.png)

Prediction raised controlled returns from **92 with fixed timing to 112**. Adding MPC
and extra body targets cost five returns when a foot corner lifted.
With or without PPO, the robot returned the same **107** pitches.

![Fixed timing and MPC with PPO both send the same slow pitch into the target. Only the fixed swing loses grip.](experiments/robobatter/paired-contact.gif)

*An [earlier test pitch](experiments/robobatter/trials.json), slowed to
1/20 speed. Both shots land fair. Watch the left force bar hit zero.*

![First landings after active hits. Crosses show grip failures, including many inside the shaded target.](experiments/robobatter/landings.png)

**29 of the 36 lost grips still put the ball in the target.** A camera
pointed downfield would have counted them as successes.

## What if PPO just picks where to aim?

I shortened the windup to 260 ms and the stroke to 500 ms, keeping MPC
but removing extra barrel, waist and leg targets. On the new 512-pitch
test, those changes alone raised controlled returns from **446 to 473**.

At commitment the actor reads predicted sideways position, velocity
and uncertainty. It picks **−8, 0 or +8 mm**. The critic estimates
reward: one point at center, zero at the 25 cm edge and −1 for failure.
PPO favors choices that beat that estimate but clips the incentive for
large updates. The planner still checks every choice.

![Fixed center and PPO on seed 42003. Both hit at 1.029 seconds. PPO moves the aim 8 mm and lands the ball just 1.8 mm from center.](experiments/robobatter/aim-pair.gif)

*Same pitch, same contact time. Shifting the aim 8 mm changed the first
landing from 50.7 mm off center to 1.8 mm. The green strip is 10 cm wide.*

Of **1,024 training lobs**, 1,023 allowed a swing. I simulated each aim
and trained three policies on 32,768 replay draws apiece. Each saw only
its chosen reward. The **512 test lobs** fell outside the training
range of 1.18–1.32 m/s horizontally.

| PPO aim (seed 210) | Training | Unseen |
|---|---:|---:|
| Active barrel hit | 98.0% | 96.5% |
| Controlled return | 96.9% | 94.3% |
| Controlled and within 5 cm | 42.6% | 41.4% |
| Aim split (−8 / 0 / +8 mm) | 37 / 28 / 35% | 34 / 29 / 37% |
| Median sideways error on controlled returns | 56.7 mm | 57.7 mm |

![Eight controllers on the same 512 pitches. Fixed center returns 500 but centers 138. PPO centers 206 to 216 and returns 481 to 483.](experiments/robobatter/aim-results.png)

*Dark green counts centered returns. Totals include all controlled
returns. The three PPO runs share the same test pitches.*

**How much did learning add?** Simply picking the aim nearest the
forecast centered **196** shots. PPO centered **206–216**. Against
fixed center, the first policy cut median error from **88.6 to 57.5 mm**
on the 480 pitches both returned. But it also lost foot contact 24 times
versus six. I'd pick fixed center for consistency and PPO for placement.

Neither solves the biggest problem in the opening swing: keeping both
hands loaded when a 145 g baseball arrives at 90.9 mph.

[Technical notes and reproduction](ROBOBATTER_TECHNICAL.md) ·
[512-pitch aim study](experiments/robobatter/aim-512.json) ·
[128-pitch comparison](experiments/robobatter/study-128.json) ·
[Evaluation inspiration: Pioneer's badminton study](https://pioneerhumanoid.ca/blog/badminton-bimanual-rl/)
