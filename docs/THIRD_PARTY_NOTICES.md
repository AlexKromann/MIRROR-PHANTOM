# Dependency and third-party notices

## Exact wheel audit

The current Windows CPython 3.14.11 lock has 17 exact wheel entries. Wheel digests and embedded package notices were checked. These dependencies are declared, not copied into the release candidate. Install from an authorized source. Preserve each upstream package's licenses and notices if redistributing it.

| Package | Version | Package-level license |
| --- | --- | --- |
| absl-py | 2.5.1 | Apache-2.0 |
| colorama | 0.4.6 | BSD-3-Clause |
| etils | 1.15.0 | Apache-2.0 |
| fsspec | 2026.9.0 | BSD-3-Clause |
| glfw | 2.11.1 | MIT |
| iniconfig | 2.3.1 | MIT |
| mujoco | 3.14.0 | Apache-2.0 |
| numpy | 2.3.5 | BSD-3-Clause |
| packaging | 26.4 | Apache-2.0 OR BSD-2-Clause |
| pluggy | 1.7.0 | MIT |
| pygments | 2.21.0 | BSD-2-Clause |
| pyopengl | 4.0.0 | BSD-3-Clause |
| pytest | 9.0.3 | MIT |
| scipy | 1.17.0 | BSD-3-Clause |
| typing-extensions | 4.16.0 | PSF-2.0 |
| zipp | 4.1.2 | MIT |
| websockets | 16.0 | BSD-3-Clause |

Native libraries have additional rights. MuJoCo's wheel includes third-party notices such as LGPL and BSD components. NumPy/SciPy wheel notices include OpenBLAS, LAPACK, GCC runtime, BSD and other license obligations. The Python glfw wrapper's MIT license is distinct from bundled GLFW native zlib/libpng terms and Microsoft runtime files. Microsoft redistributable terms must be checked separately if shipping binaries. No dependency binaries, wheelhouse, Python distribution, MATLAB product or third-party robot implementation is included.

For installed metadata see the wheel's dist-info/METADATA and licenses. Package identities and hashes are in requirements-p3-win-x64.lock. The audit establishes license identification, not absence of known vulnerabilities or every downstream distribution obligation. A current vulnerability scan and rights clearance are required before external distribution. MATLAB scripts are optional project-authored independent verification; MATLAB software and toolboxes are excluded.

## External research implementations

Primary references were studied historically, including RPNA, BIRDy, Pinocchio, ext_observer, ZonoOpt, FloBaRoID, zonopy-robots and Franka dynamics. The candidate packages project implementation only, without third-party external repository source or imported robot meshes. Gaz/Franka dynamics source is GPL-3.0; its source and raw logs are excluded. The external projects' own licenses do not grant rights over this project's separate source. The dependency-free browser uses project-authored procedural geometry, HTML, CSS and JavaScript; no CDN, model downloads, custom web fonts, telemetry or vendor JS are required.

## Phase 6E license disposition

Independent recheck matched all sixteen offline wheel hashes and embedded notices. Eighty exact source-origin source records were matched. Official record-level CC BY 4.0 metadata was reconfirmed for CALPAK, Skrede, KUKA 6461868 and Mendeley. KUKA 21927431 could not be independently retrieved; competing archived statements remain unresolved. Gaz GPL-3.0 source and raw records remain excluded. No third-party binaries or physical record arrays are included. The release terms for authorized project software and original nonsoftware assets are in LICENSE and ASSET-TERMS.md. The Phase 7C audit also used public dependency advisories and a separate hash-verified qualification environment.

