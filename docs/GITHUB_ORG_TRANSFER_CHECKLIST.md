# GitHub Organization & Custom Domain Transfer Checklist (`github.com/MizanBench` & `mizanbench.org`)

Use this checklist when moving MizanBench to its dedicated independent GitHub organization and custom web domain:

1. **Create GitHub Organization `github.com/MizanBench`:**
   - Set organization display name: `MizanBench`
   - Description: `Independent, deterministic, zero-LLM-judge benchmark authority for Arabic & Sovereign Pan-GCC AI.`
   - Website: `https://mizanbench.org` (or `https://huggingface.co/spaces/MizanBench/Leaderboard` until DNS propagates)
2. **Transfer Repository Cleanly:**
   - GitHub Repo Settings → Danger Zone → Transfer ownership from `abdulrahimiqbal/mizanbench` to `MizanBench/mizanbench`.
   - GitHub automatically sets up permanent HTTP/Git redirects from `abdulrahimiqbal/mizanbench` to `MizanBench/mizanbench`.
   - Update local remote: `git remote set-url origin https://github.com/MizanBench/mizanbench.git`.
3. **Enable GitHub Pages for `docs/` Landing Page:**
   - Repo Settings → Pages → Source: `GitHub Actions` (`.github/workflows/pages.yml` is already configured!).
   - Once live at `https://mizanbench.github.io/mizanbench/`, add custom domain `mizanbench.org` (or `mizanbench.ai`) in Pages settings and enforce HTTPS.
4. **DNS Records for `mizanbench.org` / `mizanbench.ai`:**
   - Apex `@` `A` records pointing to GitHub Pages IPs (`185.199.108.153`, `185.199.109.153`, `185.199.110.153`, `185.199.111.153`).
   - `CNAME` record `www` → `mizanbench.github.io`.
   - Optional `CNAME` subdomain `leaderboard.mizanbench.org` → custom domain redirect to `https://huggingface.co/spaces/MizanBench/Leaderboard`.
5. **Sync Upstream References:**
   - Update repository URL in `CITATION.cff`, `pyproject.toml`, `space/README.md`, and `MizanBench/MizanBench-v2` dataset card.
