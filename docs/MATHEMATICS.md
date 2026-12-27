# Mathematics and what the evidence means

## Mechanical dynamics

A rigid manipulator's joint coordinates \(q\) and velocities \(v\) satisfy

$$
M(q)\dot v + C(q,v)v + g(q) + \tau_f = \tau_j + J(q)^T F.
$$

Here \(M\) is the positive-definite inertia matrix in rotational coordinates, \(g\) is gravity torque, \(\tau_f\) accounts for friction, \(J\) maps velocity into tip velocity, \(F\) is external tip force, and \(\tau_j\) is transmitted joint torque (N·m). The virtual-work identity \(F^TJv=(J^TF)^Tv\) explains why \(J^T\) converts a force to generalized torque.

In a compliant drive, motor angle \(\phi\) and motor angular velocity differ from \(q\) and \(v\). In a simple reduction \(N\), spring displacement is \(e=\phi/N-q\). With deadband \(b\), define deformation \(x=\operatorname{sign}(e)\max(|e|-b,0)\). Under a conservative spring \(k\) its stored energy is \(kx^2/2\), and the elastic torque is \(kx\) in the engaged regime. Damping and gearbox loss dissipate energy. Motor inertia contributes an additional kinetic storage term. A simplified rotor balance is \(I_m\ddot\phi=\tau_m-\tau_{\rm loss}-\tau_j/N\) with the declared ideal reduction convention. Measured motor torque is insufficient to infer delivered joint torque without rotor dynamics, transmission and calibrated losses. Backlash engagement changes the active equations. Sampled convergence and energy checks have finite tolerances and cannot certify every switching event.

## Causal momentum balance

Define \(p=Mv\). With the convention \(\dot M=C+C^T\), the nominal link momentum identity is

$$
\dot p=\tau_j+C^Tv-g-\tau_f+J^TF.
$$

A generalized momentum observer integrates the known nominal terms and feedback \(r=K(p-\hat p)\), using \(\dot{\hat p}=\tau_j+C^Tv-g-\tau_f+r\). For perfect nominal functions, fixed positive diagonal \(K\) and continuous signals, \(\dot r=K(d-r)\) where \(d=J^TF\). The first-order response to a step \(D\) at \(t=0\) with zero initial residual is \(D(1-e^{-Kt})\) for a scalar channel. Even perfect dynamics has a latency and attenuates high-frequency or rotating loads. Discrete implementation, model mismatch and sensor timing introduce additional error.

The receiver explicitly separates acquisition, device timestamp, host arrival and consumer deadline. Only admitted measurements available by the deadline are used. Missing/stale/inconsistent frames yield unavailable status or abstention. Development and held-out scoring truth is separate. Four comparator variants include momentum gains 10 and 15, a 200 ms window and a torque-input momentum formulation.

## How adaptation hides an external load

For a constant residual \(D>0\) and exponential center update \(z_{k+1}=(1-a)z_k+aD\), with \(0<a<1\) and \(z_0=0\), then \(D-z_k=D(1-a)^k\). With fixed strict warning threshold \(h>0\), the first suppression update satisfies \(D(1-a)^k\le h\). If \(D>h\), then \(k=\lceil\log(h/D)/\log(1-a)\rceil\). The comparison at equality depends on numeric precision. Larger \(a\) reduces that time. The calculation assumes a persistent scalar score and fixed \(h\). Variable thresholds and signed residuals require separate treatment.

Let \(r=d+e\), \(\|d\|_\infty\ge D\) and \(\|e\|_\infty\le E\). Center movement \(z\) and growth \(\Delta h\ge0\) in a strict detector \(\|r-z\|_\infty>h_0+\Delta h\) consume separation. The reverse triangle inequality yields

$$
\|d+e-z\|_\infty \ge \max(0,D-E-\|z\|_\infty).
$$

This bound is sharp on the stated unconstrained norm sets. Choose \(d\) along the direction of \(z\) rescaled, with error acting to cancel the remainder. When \(z=0\), choose any unit direction. If the lower bound is zero, construct cancellation. For a positive margin \(\delta\), a sufficient protective budget is

$$
\|z\|_\infty + \Delta h \le B=D-E-h_0-\delta.
$$

A negative budget provides no certificate. \(E\) must include residual filtering lag, uncertain dynamics and measurement errors. The result is an application of established norm inequalities with a project-specific conditional detector formulation.

## Operational observability

Suppose a nonempty compact compatible set \(U\) of external torque contains \(d\). Let \(L=\min_{x\in U}\|x\|_\infty\) and \(W=\max_{x\in U}\|r-x\|_\infty\). The public budget is \(B_{\rm pub}=L-W-h_0-\delta\). Since \(\|r\|_\infty\ge L-W\), any nonnegative public budget implies the fixed warning already. With the same fixed reference and threshold, positive margin, feasible budget expenditure and fixed fallback for absence or insufficient evidence, the architecture has exactly the fixed warning mask. Algebraic mask equality holds without true containment. Physical interpretation requires a valid containing set.

For correlated bias shared across measurements, support functions \(h_U(a)=\sup_{x\in U}a^Tx\) permit tractable outer enclosures. Independence matters. \(h_{U+V}(a)=h_U(a)+h_V(a)\) when every pair is allowed, and shared constant bias cannot be averaged away by collecting more samples. A box can enclose a set while concealing correlation and true direction. Derived intervals are conditional on all assumed bounds. Invalid calibration may exclude truth. Certification of stored floating-point LP data by feasible dual bounds cannot authenticate a sensor.

## Identifiability and exact ambiguity

A linear mechanical regression with possible structured disturbances is \(y=Y\theta+Z\beta+\epsilon\). Projection \(P=I-ZZ^\dagger\) removes the allowed disturbance span. A parameter \(\theta\) is uniquely distinguishable in the noiseless restricted model if no nonzero admissible parameter difference lies in \(\operatorname{null}(PY)\). Small singular values give high sensitivity to error. Mere rank does not establish reliable estimation. Physical parameter feasibility and torque prediction are different objectives.

At static pose an added 0.030 kg point payload contributes weight 0.2943 N with \(g=9.81\ \mathrm{m/s^2}\). An external force difference of the same size and opposite gravity effect yields identical net generalized torque. If independent force readouts have a shared admissible bias of ±0.14715 N, both worlds can produce the same readout. Two sensors that agree but share this offset do not discriminate. Similarly, nominal damping \(b\) with external torque \(-\Delta b\,v\) has the same dynamics as damping \(b+\Delta b\) with zero external torque, whenever that input is admissible. These are exact model counterexamples. More excitation can improve a restricted regressor but cannot distinguish worlds whose allowed external input follows exactly the same feature.

A compatible region for \(\theta\) can support a proposed step along a nonzero direction \(v_\theta\). For squared Euclidean estimation error, all-world non-increase requires

$$
\|\hat\theta+s v_\theta-\theta\|^2-\|\hat\theta-\theta\|^2
=2s v_\theta^T(\hat\theta-\theta)+s^2\|v_\theta\|^2\le0.
$$

For \(s>0\), this requires \(\inf_{\theta\in U}v_\theta^T(\theta-\hat\theta)>0\) and \(s\le2\inf_{\theta\in U} v_\theta^T(\theta-\hat\theta)/\|v_\theta\|^2\). Invalid truth containment can undo the result. Parameter loss alone cannot certify closed-loop safety or physical identity. MIRROR issues shadow proposals. Active adaptation remains HOLD.

## Evidence classification

The momentum identity, set support algebra, linear rank, CUSUM, first-order filters and convex quadratic expansion are established. The project independently checked specific dynamics, conditional norm budget, public-mask equality, static equivalence, and finite-domain parameter step. The application, falsification and causal engineering integration are candidate contributions pending human originality review. In the held-out Phase 5H histories, the shared-budget algorithm missed no scorer-qualified sample but performed worse overall than a fixed observer for sustained events. The common-reference interval contained 10,507/10,507 available simulated truths, but no scorer-qualified protection premise was established operationally. Correlated samples and restricted models prevent population inference. See CITATION.md for antecedents.

