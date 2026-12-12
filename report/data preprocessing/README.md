# Data preprocessing

Standalone review of the dataset and data preprocessing sections using the repository school template. The document numbers its sections from 1; the full team report should assign its own section numbering when integrating the two content files.

## Compile

Select `data preprocessing.tex` as the main file and use XeLaTeX. In Overleaf, upload this folder with its `figures` directory and select XeLaTeX in Settings. For a local installation, run:

```text
xelatex "data preprocessing.tex"
bibtex "data preprocessing"
xelatex "data preprocessing.tex"
xelatex "data preprocessing.tex"
```

`dataset.tex` and `preprocessing.tex` contain the text, `references.bib` contains the APA references, and the four files in `figures` are the figures used by the report. `xmum_asg.cls` is an unchanged copy of the shared school template; its license is included in `TEMPLATE_LICENSE`.

## Review status

AI-assisted review material. Student review and course-policy compliance are required before submission. The report is a source contribution for review, not a declaration that the complete team report is ready for submission.

Counts and pipeline descriptions were checked against the repository and recorded data audit. The 61-test result refers to the previously recorded CPU test run; this report-only change does not claim a new model-training or accuracy replication. The approximate C23 mapping, unrecorded legacy normalization derivation and unresolved archive ROI endpoint convention remain stated limitations.
