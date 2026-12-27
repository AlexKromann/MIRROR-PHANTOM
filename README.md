# MIRROR / PHANTOM

When a robot sees unexpected torque, can it distinguish an external disturbance from a change in its own mechanics? MIRROR / PHANTOM studies that question through mathematical counterexamples, causal estimation, and reproducible simulations.

![Educational two-joint simulator showing the arm, motion controls, adjustable payload and an external force arrow](docs/images/laboratory.png)

The screenshot shows the educational browser model. Open [the offline laboratory](site/offline.html) from a local checkout to run it. The laboratory also replays 20 compliant MuJoCo simulations and includes interactive mathematical examples.

## Architecture

| Component | Role |
| --- | --- |
| Causal acquisition | Keeps acquisition, device timestamp, host arrival and processing distinct. Admits only measurements available by deadline. |
| PHANTOM | Uses a fixed-reference momentum observer to flag unexplained joint torque and reports uncertainty under stated assumptions. |
| MIRROR | Searches for mechanically compatible parameters and can abstain. Candidate updates stay in a shadow model. |
| Simulation and replay | Uses analytic and MuJoCo dynamics for verification. The browser's separate live model is a simplified two-joint visualization. |

Python is the primary implementation. MATLAB checks are optional. The browser laboratory has no external runtime library.

## Findings

- **Detection has conditional limits.** In the derivation, if disturbance magnitude is at least D, error is at most E, and the adaptive center moves by norm Z, the shifted residual magnitude is at least max(0, D − E − Z). Measurement error, model mismatch and observer lag affect whether the premise holds.
- **Detection and attribution are different.** A 30 g payload change, an admissible opposing force difference, and shared sensor bias can yield identical observations at a static pose.
- **The simpler observer performed better on sustained-active samples in the frozen bank.**

| Phase 5H, 20 held-out compliant MuJoCo scenarios | Warnings |
| --- | ---: |
| Fixed-reference observer, sustained-active samples | 2,163 / 2,380 (90.9%) |
| Shared-budget adaptive observer, same samples | 1,414 / 2,380 (59.4%) |
| Each observer, scorer-qualified premise samples | 1,134 / 1,134 |
| Common-bias reference, operationally certified premises | 0 / 1,134 |

Samples within scenarios are correlated. The counts describe these runs. Recorded physical dataset work informed the limitations, including calibration and incomplete labels. There is no physical prototype validation or operational safety evidence. Mathematical priority remains unverified, and automatic mechanical adaptation is disabled.

## Installation and quick verification

The qualified lock targets CPython 3.14.11 on Windows x64 (MuJoCo 3.14.0). Start from the checkout root. Node.js is optional for the JavaScript numerical test.

~~~powershell
$python = "path\to\verified\python.exe"
& $python -m venv .venv
.venv/Scripts/python.exe -m pip install --require-hashes --only-binary :all: -r requirements-p3-win-x64.lock
.venv/Scripts/python.exe -m pip check
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe tools/build_site.py
.venv/Scripts/python.exe tools/check_static.py
node tools/test-browser-numerics.cjs
~~~

Run the [reproducibility commands](docs/REPRODUCIBILITY.md) for the exact mathematical checks and synthetic replay, or regenerate the full compliant bank. Use the [deployment guide](docs/DEPLOYMENT.md) to test and prepare the static site.

## Attribution and reuse

AI assisted code, mathematical checking, simulated review and writing under project direction. See [mathematical foundations](docs/MATHEMATICS.md), [citations](docs/CITATION.md), [data provenance](docs/DATA_PROVENANCE.md) and [third-party notices](docs/THIRD_PARTY_NOTICES.md).

[Apache-2.0](LICENSE) applies to eligible original software. See [asset scope](ASSET-TERMS.md) for nonsoftware material and [third-party notices](docs/THIRD_PARTY_NOTICES.md) for dependencies.


