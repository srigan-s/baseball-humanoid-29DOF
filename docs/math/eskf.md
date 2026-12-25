# M8 contact-aided error-state EKF — design contract

Scope: double-support estimation and measured-state control. No M9 MPC, grasping,
walking or new contact anchors after a step. Existing truth-driven controllers
remain explicit oracle baselines. Normal controller entry points accept only
immutable timestamped sensor packets; simulation truth is confined to sensor
synthesis and the independent evaluation harness. This is an architectural API
boundary, not a Python security sandbox against hostile introspection.

## Frames, nominal state and observability

World Z-up, g=[0,0,-9.81] m/s². R maps pelvis/IMU coordinates to world; quaternion
storage is wxyz. A separately derived scene has a named IMU at the pelvis origin
with identity IMU-to-pelvis rotation and zero translation. Thus the accelerometer
measures specific force f=Rᵀ(a_world-g), and a level stationary sensor reads +g
on Z. The sensor adapter adds its own noise; no assumed lever-arm cancellation.

Core nominal state (p,v,R,bg,ba), 15-dimensional error [dp,dv,dtheta,dbg,dba],
right orientation perturbation R_true=R Exp(dtheta). Two retained foot-anchor
positions cL,cR add six covariance coordinates. Their initial values are inferred
from the configured local-frame initialization and encoder FK, never true foot
poses. Their covariance and cross-correlations are augmented with the derivative
of p+R r(q). A known initial nominal posture/orientation defines the local frame,
with explicit uncertainty; it is not online localization from simulator truth.
Global translation and yaw are gauge freedoms. Contact constraints only limit
relative drift. No full observability or consistent-InEKF claim is made.

## Propagation

omega=gyro-bg; f=accelerometer-ba. R+=R Exp(omega dt);
a_world=R f+g; v+=a_world dt; p+=v dt+0.5 a_world dt².
A midpoint rotation is used for nominal acceleration. Biases and anchors have
zero deterministic derivative. Continuous error Jacobian blocks:

    F_pv = I
    F_vtheta = -R [f]x, F_vba = -R
    F_thetatheta = -[omega]x, F_thetabg = -I.

All other core blocks are zero. G maps gyro noise through -I into theta,
accelerometer noise through -R into velocity, and independent bias random walks
into bg/ba. Spectral densities have units rad/s/sqrt(Hz), m/s²/sqrt(Hz), and bias
units/sqrt(s). Sensor config distinguishes these from per-sample noise std.
Anchor random walk is small for reliable contact and larger while rejected.
Covariance discretization uses second-order Phi=I+Fdt+0.5F²dt² and a positive
Gauss-quadrature approximation to integral Phi(s) GQcGᵀ Phi(s)ᵀ ds. The accepted
step size is bounded; missing data increases uncertainty rather than freezing P.

## Contact residual and update

Encoder FK returns r_i in pelvis coordinates. Measurement residual is

    y_i = c_i - (p+R r_i)
    H_i = [I, 0, -R[r_i]x, 0, 0, ...,-I_anchor_i,...].

Encoder uncertainty maps through the joint Jacobian. The implemented measurement
floor also covers geometry/contact compliance. Anchors are retained during
rejection: reacquisition never replaces an anchor with a truth pose or arbitrary
covariance reset. A walking/reanchoring algorithm is outside this milestone.
Updates are gated by noisy normal load (hysteresis), sensor freshness, estimated
foot speed and normalized innovation squared yᵀ S⁻¹ y. Position and a correlated
zero-velocity correction are not stacked as independent observations.

K=P Hᵀ solve(S); delta=K y. Inject dp,dv,dbg,dba and anchor errors additively,
R+=R Exp(dtheta). Joseph update preserves PSD:

    P_temp=(I-KH)P(I-KH)ᵀ+K V Kᵀ.

Reset tangent covariance using the SO(3) right Jacobian Jr(dtheta) in the attitude
block, then symmetrize. Finite values, quaternion norm and covariance PSD are
checked in tests and sampled diagnostics. Linear solves replace matrix inversion.

## Timing and runtime decisions

Sensor clocks are deterministic integer multiples of 0.002 s physics: IMU 500 Hz,
encoders 250 Hz, pressure 100 Hz. Independent sequence numbers, acquisition times
and delivery times accompany packets. Delay/dropout/quantization and bias random
walk are seeded. Fixed-lag chronological fusion waits for the configured maximum
delivery delay. Late/out-of-order/duplicate packets are rejected and counted,
not silently relabeled with arrival time. An estimated snapshot may be predicted
forward to the controller tick with bounded zero-order-held IMU and encoder
velocity; excessive sample age causes a sensor-only watchdog abort.

Sensor-only controller dynamics use a separate MjData built from estimated base
and measured joints. Measured-pressure guards replace true contact queries;
estimated tilt/height replace true pose guards. Evaluation alone may label a true
fall or log true foot slip. No estimator output overwrites simulation truth.

## References

Hartley et al., [Contact-Aided Invariant Extended Kalman Filtering](https://arxiv.org/abs/1904.09251)
motivates contact-aided estimation and observability analysis. This implementation
is a conventional right-error ESKF, not a reproduction of the InEKF algorithm.
MuJoCo [sensor semantics](https://mujoco.readthedocs.io/en/stable/XMLreference.html#sensor-accelerometer)
are checked against the installed engine through static/rotation tests.

## Why these choices matter

**Why not correct immediately?** Linearizing the initial anchor gives
`dc = dp - R[r]x dtheta + R J dq`. The shared pose terms correlate both
anchors with the base and each other. The prior adds an independent contact
floor for each foot. Reusing the same encoder sample as a fresh measurement
would count its information twice. Pressure can still establish support, but
correction waits for a newer encoder sequence.

**How accurate is the covariance step?** For frozen F and mapped noise Q,
the exponential of `dt * [[F,Q],[0,-Fᵀ]]` has upper blocks `Phi,B`.
The exact discrete noise is `B Phiᵀ`. The unit test compares this reference
with a 2 ms rotating, accelerating step with one rejected anchor. This checks
discretization, not whether the assumed physical noise is calibrated.

**Why report yaw separately?** The norm of the rotation logarithm gives
geodesic attitude error, but its third component is not generally heading.
We subtract world headings from the first columns of the estimated and true
rotations and wrap to the principal interval. This assumes a nonvertical
forward axis, appropriate for upright double support.

**Does small error imply calibrated uncertainty?** No. Mean normalized
innovation squared was 0.007–0.028 across the three nominal scenarios, far
below the ideal ungated three-coordinate expectation of 3. The 2 mm contact
floor, shared errors, temporal correlation and gating limit interpretation.
The covariance appears conservative; small errors inside marginal bands
are not proof of consistency. See [validation](../PROGRESS.md#m8-validation).
