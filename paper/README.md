# Manuscript

`main.tex` builds the anonymous TMLR review PDF with the official template.
`preprint.tex` builds the same text with the template's preprint option.

```sh
tectonic -X compile main.tex
tectonic -X compile preprint.tex
```

The current portfolio tables use calendar-aligned daily holdings, next-session-close
execution, and test candidates selected without future-label availability.
From the repository root, run `python paper/scripts/timing_stats.py --tables` to
regenerate them from aggregate returns. No model training or licensed inputs are
needed for that step. See `../REPRODUCING.md` for the full protocol and package
contents, and `REVISION_STATUS.md` for completed work and remaining limitations.

The earlier fixed-label report remains in `artifacts/revision/`; its reporting
script writes legacy tables there and does not overwrite the manuscript.
