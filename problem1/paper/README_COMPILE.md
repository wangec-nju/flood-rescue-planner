# Compiling the paper

The class file loads `ctex` and `ifxetex`, and uses `newtxtext`/`newtxmath`. It must therefore be
compiled with **XeLaTeX**, not pdfLaTeX.

## When a data run finishes

The paper reads from one result bundle, not from separate result folders. The handoff order is:

1. Update your `q1`–`q5` object in `contracts/result_bundle.json`.
2. Set `claim_status`:
   - `paper_grade`: may enter the main results and conclusions;
   - `provisional_dry_run`: methods/dry-run demonstration only;
   - `diagnostic_only`: limitation or failure analysis only;
   - `blocked`: state what data is missing, do not write a result.
3. Put every figure, table, raster or report path in `artifacts`.
4. Validate and regenerate the paper tables from the repository root:

```bash
python contracts/validate_bundle.py contracts/result_bundle.json --check-paths
python contracts/validate_bundle.py contracts/result_bundle.json --emit-tex problem1/paper/generated
```

5. In `main.tex`, either replace the matching hand-written table with:

```latex
\input{generated/q2_metrics.tex}
```

   or copy the values from the generated table into the existing table. Do not keep two different
   versions of the same table.
6. Recompile with XeLaTeX twice.

If a number is missing, keep it `null` in the bundle and explain the missing data in
`limitations`. Do not fill it with 0 or invent a value to make the table complete. If the paper
already contains a number that is not in the bundle, add it to the bundle or remove it before
submission.

Do not edit `generated/*.tex` by hand. They are views of `contracts/result_bundle.json`; change the
bundle and regenerate.

## Overleaf (easiest)

1. Upload the whole `paper/` directory: `main.tex`, `apmcmthesis.cls`, `apmcmthesis.cfg`,
   `qc_geometry.png`, `qc_splits.png`, and `generated/` if `main.tex` uses `\input`.
2. Menu → Compiler → **XeLaTeX**.
3. Recompile. The table of contents needs two passes, which Overleaf does automatically.

## Local

```bash
xelatex main.tex
xelatex main.tex      # second pass fills the TOC and cross-references
```

Required packages beyond a standard TeX Live install: none. The class itself loads `booktabs`,
`amsmath`, `multirow`, `graphicx`, `ctex`, `newtxtext`, `newtxmath`, `caption`, `enumitem`,
`fancyhdr` and `appendix`; `url` is loaded by `main.tex` because the reproducibility appendix uses
`\path{}`.

## What to expect

The draft is 688 lines with 12 sections, 10 tables and 2 figures. All figures referenced exist in
this directory. There is no Chinese text in the body, so the paper renders as English even though
the class is CJK-capable.

## Before submitting

- Replace `\baominghao{apmcm263XXXXX}` with the real registration number.
- The `main.pdf` currently in this directory is the **old** data-preparation draft and does not
  correspond to `main.tex`; recompile before submitting.

## If compilation fails

The most likely causes, in order:

1. **Wrong compiler.** `ctex` under pdfLaTeX aborts almost immediately. Switch to XeLaTeX.
2. **Missing figure.** Both figures are in this directory; if you copied only `main.tex` elsewhere,
   copy the PNGs too.
3. **`\path{}` undefined.** That means `\usepackage{url}` was dropped from the preamble.

The file was checked statically before commit: environments balanced (33 `\begin` / 33 `\end`),
braces balanced (219 / 219), all ten tables have consistent column counts, and there are no
non-ASCII characters. It has not been compiled here because this machine has no TeX installation.

## Supporting materials

The Python source files and reproduction instructions are in the supporting materials archive.
To reproduce the retained Hengzhou transfer, set `S1POST_MODE=real` and run
`problem3/p3_s1post_test.py` with the input data in the documented layout.
