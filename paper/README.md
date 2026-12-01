# Manuscript

- `manuscript.md` — canonical source (Markdown with LaTeX math and pandoc
  citations). Readable as-is.
- `manuscript.docx` — built from the above, figures and references included.
  Opens in Word / Google Docs.
- `refs.bib` — bibliography.
- `progress_report.md` / `progress_report.docx` — supervisor-facing summary of
  what this version adds relative to the base paper, with the cluster plan and
  open questions. Rebuild it the same way as the manuscript.

## Rebuild

```bash
cd paper
# docx (no LaTeX needed)
pandoc manuscript.md -o manuscript.docx --citeproc --bibliography=refs.bib \
       --resource-path=.:..

# PDF, if you have a TeX installation or Overleaf
pandoc manuscript.md -o manuscript.pdf --citeproc --bibliography=refs.bib \
       --resource-path=.:.. --pdf-engine=xelatex -V geometry:margin=1in
```

Overleaf: create a project, upload `manuscript.md` + `refs.bib` + `../figures/`
(figure 4 and 5), and compile with `pandoc` locally or paste into a LaTeX
template.

## Figures used

| paper figure | file | produced by |
|---|---|---|
| Fig. 1 | `../figures/figure4.png` | `scripts/fig4_compute.py` → `scripts/fig4_plot.py` |
| Fig. 2 | `../figures/figure5.png` | `scripts/fig5_compute.py` → `scripts/fig5_plot.py` |

Before submitting, replace the author block in `manuscript.md` (front matter)
with your name and affiliation.
