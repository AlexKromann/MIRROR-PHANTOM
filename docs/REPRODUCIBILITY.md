# Reproducibility

## Qualified platform and scope

The release lock qualifies Windows x64 CPython 3.14.11 with NumPy 2.3.5, SciPy 1.17.0, MuJoCo 3.14.0 and pytest 9.0.3. The isolated build was verified by the publisher SHA-256. Python 3.13.14 and MuJoCo 3.3.7 were used for original archived runs. These historical results and pinned artifacts were preserved. Use a supported interpreter and the current release lock for this checkout.

Run commands from the candidate root using the interpreter from the setup in [README](../README.md). In these examples the environment is active. Creating or obtaining dependencies is subject to local authorization.

## Quick reproducible checks

```powershell
python -m pip check
python -m pytest -q
New-Item -ItemType Directory -Force results/Phase-5G,results/Phase-5H | Out-Null
python -m phase5g.mathematics
python -m phase5h.mathematics
$protocol = (Get-Content experiments/p6-a-qualification-protocol.sha256).Trim()
python -m src.mirror_phantom.cli --output results/verification/synthetic-interface.json --protocol-sha256 $protocol
node tools/test-browser-numerics.cjs
python tools/verify_reproduction.py
python tools/build_site.py
python tools/check_static.py
```

The verification script requires the expected deterministic mathematics and synthetic interface JSON to compare exactly, checks frozen mask counts and numerical browser tests. Reported execution timings are descriptive and may vary with machine load. Node runs the JavaScript calculations without the browser DOM. The independent SciPy integration fixture and 100-state dynamics comparison use a distinct computation path. Statement of equivalence is bounded by the tested models and samples.

## Recompute full compliant bank

Run after the quick checks. The two development cases provide frozen baseline tuning. The remaining twenty cases are held-out historical simulations. Phase 7C separately spot-checked two plant cases against independent Cartesian integration under the new engine. The full old-bank evidence comes from the historical qualification. This is reproduction of the fixed historical protocol, with no fitting to held-out outcomes or relaxed tolerance. The solver uses multiprocessing and can take considerable time. Generated files remain under ignored results/.

```powershell
python -m phase5h.plant
python -m phase5h.benchmark
python -m phase6a.qualification
python tools/verify_reproduction.py --full
```

The full verifier compares all score masks and eligibility exactly, and checks regenerated q, external force/torque, residual and timestamps against the archived fixtures with the pre-existing 1e-9 numerical comparison scale. The fixture pose and truth are scorer-side only. Phase 6A separately checks all four causal observers on regenerated packets.

## Static build and server

```powershell
python tools/build_site.py
python tools/check_static.py
python -m http.server 8768 --bind 127.0.0.1 --directory site
```

In a second terminal from the root: `python tools/check_static.py --http http://127.0.0.1:8768`. Open http://127.0.0.1:8768/index.html in a browser. Stop the server with Ctrl+C. To avoid a server use site/offline.html, whose inert JSON data are embedded; the source assets remain local. Keep the whole site folder together. The local Python server does not enforce Cloudflare headers.

Historical physical records are not bundled; the aggregate provenance and rights limits are in DATA_PROVENANCE.md. The original cumulative research archive contains earlier incomplete source reconstruction and negative experiments. See the README for selected reproduced results and limitations.

