# Static laboratory deployment

Serve only the generated site directory. The root contains index.html, research.html, an offline entry, assets, inert replay JSON, and response-header rules. Neither Python nor Node is required on the hosting server. The static output fits the Cloudflare Pages free static limits.

## Local verification

Run python tools/build_site.py and python tools/check_static.py from the repository root. For HTTP testing, run python -m http.server 8768 --bind 127.0.0.1 --directory site. Open http://127.0.0.1:8768/index.html and exercise live, replay and math modes. The local Python server does not apply the Cloudflare headers. Open site/offline.html for bundled local replay. Use the research summary for evidence and limitations.

## Cloudflare Pages after explicit authorization

1. Confirm the approved commit, asset terms and destination. For a new standalone Pages Direct Upload project, upload the reviewed site-only ZIP using the dashboard. The ZIP is rooted at index.html. No CLI installation, service upgrade, Functions or secret is required.
2. Keep GitHub and Pages release actions separate. Git integration can deploy on push. For a Git-connected project, confirm the output directory is site, the build step is empty, and automatic publication is disabled until explicitly approved. For an existing portfolio copy, scope _headers to the approved nested prefix and merge rules at the publish root. Confirm the actual portfolio route first.
3. Review the HTTPS preview and test nested relative paths, all case files, actual response headers, replay integrity, mobile layout and accessibility. Use real access controls if the preview is intended to be private. The included noindex metadata and robots rules affect crawling only.
4. Record the verified URL after explicit public deployment approval. Retain the last reviewed deployment for rollback. Update repository and portfolio links after verification. Search-indexing policy is a separate owner decision.

Sources: [Direct Upload](https://developers.cloudflare.com/pages/get-started/direct-upload/), [free-plan limits](https://developers.cloudflare.com/pages/platform/limits/), [headers](https://developers.cloudflare.com/pages/configuration/headers/), [Git integration](https://developers.cloudflare.com/pages/get-started/git-integration/).
The site export includes the Apache software license and the separate asset scope statement. The verify-and-package workflow checks a fixed allowlist before any upload. Exclude the workspace, dependency wheels and research verification logs. The current configuration is intended for a scoped static deployment. Noindex is crawler guidance. If a private preview is needed, confirm actual access controls before placing any sensitive material online.
