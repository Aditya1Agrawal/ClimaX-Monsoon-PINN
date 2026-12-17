# M.Tech thesis (Project Work – Phase I, rough draft)

LaTeX source for the thesis *Physics-Informed Regional ClimaX for Multi-Hazard Extreme Weather Prediction over India*.
It follows the NIT Tiruchirappalli thesis guidelines (July 2008):
- A4 paper; margins 1" top/bottom/right and 1.5" left;
- Times 12 pt with 1.5 line spacing (the abstract is double spaced);
- "CHAPTER n" and the chapter title centred, 14 pt bold capitals;
- section titles 12 pt bold capitals; subsection titles 12 pt bold title case;
- page numbers at the bottom centre: Roman in the preliminaries, Arabic from Chapter 1;
- table captions above tables and figure captions below figures, numbered by chapter;
- author-year references in the Annexure 10 style;
- part order as in the guidelines (title page, bonafide certificate, abstract, acknowledgements, contents, lists, abbreviations, chapters, appendices, references).

## Compile
- **Overleaf (easiest):** New Project → Upload Project → upload `thesis_overleaf.zip`. Set the compiler to pdfLaTeX and the main document to `main.tex`.
- **Locally:** run `pdflatex main.tex` twice (TeX Live or MiKTeX), so that the table of contents and cross-references are filled in.

## Before submitting, fill in or check
| Where | What |
|---|---|
| `main.tex` → `\submonth` | Month and year of submission (currently NOVEMBER 2026) |
| `front/bonafide.tex` | Name of the Head of the Department; academic year |
| `front/acknowledgements.tex` | Personalise the acknowledgements |
| `front/titlepage.tex` | Used as both the cover page and the inside cover page |

## Structure
`main.tex` (layout and order) · `front/` (title page, bonafide certificate, abstract, acknowledgements, abbreviations and notations) · `chapters/` (6 chapters and the appendices) · `references.tex` · `figures/` (copied from `docs/mtech/`; the bar charts and diagrams are drawn in TikZ/pgfplots).

Every number in the text comes from `docs/mtech/results/` and `docs/mtech/HAZARD_EXPERIMENT.md`.
