# Axiom Tilt

Retrospective evaluation of text features and PPO for portfolio allocation.

The current evaluation uses daily holdings, next-session-close execution,
matched seeds, and paired block bootstrap comparisons. It removes future-label
eligibility at test time. Training retains the historical five-observation reward.

See [REPRODUCING.md](REPRODUCING.md) for data requirements, preprocessing,
training, frozen-policy replay, and commands that regenerate the manuscript
statistics from included aggregate returns. No licensed data or model binaries
are included in the anonymous review package.

- Submission PDF: `paper/main.pdf`.
- Circulation PDF: `paper/preprint.pdf`.
- Reproduction ZIP: `artifacts/revision/anonymous_code.zip`.
- Current results: `artifacts/revision/timing/available_candidates/`.
- Remaining limitations: `paper/REVISION_STATUS.md`.

Historical notebooks and experiment branches are retained locally for reference.
The reproduction guide identifies the supported commands. Original encoder
training dates remain unverified, and the evaluation is not prospective.
