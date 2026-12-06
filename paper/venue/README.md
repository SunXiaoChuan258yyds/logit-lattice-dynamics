# ICML 2027 author style

The ICML 2027 author instructions distribute a ZIP containing the conference LaTeX and BibTeX styles, three local package dependencies and an example paper. The five files listed below were copied byte for byte from that ZIP on 6 December 2026. The upstream archive has SHA-256 `52384a2a4f32e562755e44ced55a58f857f8706425f2f04904190f613531801e`. The example source and PDF remain available in the official archive. [ICML author instructions](https://icml.cc/Conferences/2027/AuthorInstructions) · [Official source ZIP](https://media.icml.cc/Conferences/ICML2027/styles/icml2027.zip) · [Example PDF](https://media.icml.cc/Conferences/ICML2027/styles/example_paper.pdf)

| Original file | SHA-256 |
|---|---|
| `icml2027.sty` | `3a61b88dc041e0f1db75cd8ff0a8e5396979cfb88cbde684333eb1a0ae585e30` |
| `icml2027.bst` | `0ec3d5eb9b02efb7e0b44a32f3775882f42a743d0bdc618f34e6936309b98764` |
| `algorithm.sty` | `93fd0eb31c112eb405833db8f1d7f5d238c7e691b1c05680d7276e68f36d564a` |
| `algorithmic.sty` | `48d18794a5d97c0479a588cc2eac0917992feb9da83acc4631b8f55757d80f9b` |
| `fancyhdr.sty` | `9130c52f91087abc6d223164ffa587e207e3257fcbcd069ef09ecb5391043f14` |

These are third-party files. Their original copyright and licensing notices are retained. The bibliography style identifies the LaTeX Project Public License version 1 or later, and the bundled `fancyhdr.sty` identifies version 1.3 or later. The repository's MIT grant covers its contributors' own work. The original ZIP is the authoritative source for the conference distribution. [LaTeX Project Public License](https://www.latex-project.org/lppl/)

Place this directory on the TeX and BibTeX style search paths to reproduce the official appearance. With `paper/` as the working directory, prepend `./venue;` to `TEXINPUTS` and `BSTINPUTS` on Windows, or `./venue:` on Unix. Preserve the trailing separator or the inherited default search path. Use bibliography style `icml2027`. The official example also places `\printAffiliationsAndNotice{}` below the title. The public preprint option prints a dated preprint notice. The default anonymous option prints an under-review notice for actual submissions.
