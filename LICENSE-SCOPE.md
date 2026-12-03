# DZLE license scope

Copyright © 2026 Duhbub Durayhim S. Aldawsari. All Rights Reserved, subject to the grants below. Licensing contact: [duhbobaldo@gmail.com](mailto:duhbobaldo@gmail.com).

## Editions and boundaries

| Edition | Distribution and rights |
| --- | --- |
| **DZLE Research v1** | The historical [Zenodo record](https://doi.org/10.5281/zenodo.24755916) was published on 2 December 2026. Its author-licensed materials are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode.en). The same licensed content remains available under that grant when it appears in this repository. |
| **DZLE Professional** | Reserved for future, separately distributed commercial developments. Any license applies only to the rights that the author can grant, with prior grants and upstream terms preserved. Distribution requires a separate written agreement. |
| **DZLE Private Core** | Nonpublic development under separate access and distribution controls. This repository and its academic verification terms grant no access to it. |

## Files in scope

- **Research v1 — CC BY 4.0.** The Zenodo record includes the paper in PDF, LaTeX and Arabic Markdown, its archived README, and the 23-file archive `dzle_code_and_benchmarks.zip`. The current repository contains identical paper files under `paper/`. The archived content also matches the current `zero-four-paths.py`, `system_adapter.py`, `test_nonlinear_engine.py`, `apple-zero-sequence.drawio`, `results_v2.json`, `results_v5_autoridge.json`, the Python scripts and report under `crisis-sequence/`, the research note under `exa-results/`, and the scripts, report, benchmark results and three series under `nonlinear-benchmarks/`, with line-ending differences in some files. Prior permissions remain in force for that content, subject to third-party rights.
- **Files with separate revisions.** The Zenodo and GitHub versions of `allocation_certificate.py` and `README.md` differ. The archived versions, and the already-licensed content carried into later versions, retain their prior grants. The custom terms apply only to separately copyrightable author-owned additions for which no broader permission was granted. The archived README mentions MIT and CC BY as a recommendation. The [record metadata](https://zenodo.org/api/records/24755916) identify CC BY 4.0 as the selected license.
- **Custom terms — Source-Available — All Rights Reserved.** The [academic verification terms](LICENSE) apply to author-owned contributions in `verify_theory_proofs.py`, the two JPEGs in `assets/`, and eligible additions to the separate revisions described above, to the extent those contributions are copyrightable and not already covered by another license. The repository's administrative and citation files are supplied for repository use and citation. The DOI and citation identify the research deposit. The custom license URL in `CITATION.cff` identifies the repository terms for the material scoped to them.
- **Third-party material.** Upstream copyright, attribution and license terms take precedence for third-party material. The presence of a dependency name, a reference or a reported result does not grant downstream rights in the original software or data.

## Third-party software

| Component | Use | Upstream terms |
| --- | --- | --- |
| Python and its standard library | Engine, tools and tests | [Python license and notices](https://docs.python.org/3.12/license.html) |
| NumPy | Allocation certificate | [BSD 3-Clause and bundled component notices](https://numpy.org/doc/stable/license.html) |
| CVXPY | Optimization model | [Apache 2.0](https://github.com/cvxpy/cvxpy/blob/master/LICENSE) |
| OSQP | Continuous optimization | [Apache 2.0](https://github.com/osqp/osqp/blob/master/docs/index.rst) |
| HiGHS / highspy | Mixed-integer optimization | [HiGHS MIT license](https://github.com/ERGO-Code/HiGHS/blob/master/LICENSE.txt). Check notices applicable to the exact binary or wheel. |
| openpyxl | Spreadsheet input | [MIT/Expat](https://openpyxl.readthedocs.io/en/stable/) |

Dependencies are obtained independently. Follow the license and notices for the installed version and any bundled components when redistributing dependencies.

## Third-party data

The crisis report identifies the upstream data used in the analysis. The original downloaded input files are not supplied in this repository. Consult each dataset's terms and give the required attribution before reuse or redistribution.

| Source | Use and applicable terms |
| --- | --- |
| [World Bank Pink Sheet](https://www.worldbank.org/en/research/commodity-markets) | Commodity prices. See the [World Bank terms for datasets](https://www.worldbank.org/en/about/legal/terms-of-use-for-datasets) and any dataset-specific attribution or third-party exceptions. |
| [FAO Food Price Index](https://www.fao.org/worldfoodsituation/foodpricesindex/en/) | Food and cereal indices. See [FAO's terms and statistical database policy links](https://www.fao.org/contact-us/terms/en/). |
| [New York Fed GSCPI](https://www.newyorkfed.org/research/policy/gscpi) | Supply-chain pressure index. See [New York Fed terms](https://www.newyorkfed.org/privacy/termsofuse). |
| [IMF PortWatch](https://portwatch-imf-dataviz.hub.arcgis.com/pages/data-and-methodology) | Maritime chokepoint data. Check the specific layer and its provider terms alongside the [IMF copyright and usage terms](https://www.imf.org/en/About/copyright-and-terms). Public retrieval alone does not establish permission to redistribute the source feed. |
