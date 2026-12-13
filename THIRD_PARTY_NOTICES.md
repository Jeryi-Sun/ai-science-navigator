# Third-party software and data

The [Figure 5 assessment table on Zenodo](https://zenodo.org/records/25151983/files/figure5_questions.csv?download=1) is original analysis data licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Its references link to works under their respective source terms.

The root MIT license covers original AI Science Navigator source code. It does
not relicense dependencies, third-party implementations, research articles or data.

- **PyMuPDF / PyMuPDF4LLM / MuPDF:** the historical PDF extraction backend is retained.
  PyMuPDF/MuPDF are offered under AGPL or a commercial license. Installing these
  dependencies does not make the entire runtime MIT-only. Read their distributed
  license texts and [official licensing documentation](https://pymupdf.readthedocs.io/en/latest/about.html#license-and-copyright).
- NumPy, SciPy, pandas, scikit-learn and their dependencies retain their respective
  licenses. CatBoost, XGBoost, LightGBM and TensorFlow are installed separately;
  this archive contains no third-party wheels, pretrained weights or binaries.
- **Micropiled-raft sample:** reconstructed Appendix A1 numerical records from
  Ahmed Elsawwaf and Hany El Naggar, *Load–Settlement Modeling of Micropiled Rafts
  in Cohesive Soils Using an Artificial Intelligence Technique*, Geosciences 15,
  120 (2025), [DOI](https://doi.org/10.3390/geosciences15040120), CC BY 4.0.
  The six-curve subset adds canonical curve/source identifiers. Full preparation
  also uses Scientific Reports DOI `10.1038/s41598-026-54119-6`, not included here.
- **Acoustic-emission sample:** David Blaha, Denis Bogomolov, Sina Zolfagharysarav, Nicola Testoni and Alessandro Marzani; original event roles and centered arrival times
  derived from [Mendeley Data v1](https://data.mendeley.com/datasets/ndwr9vb53p/1),
  DOI `10.17632/ndwr9vb53p.1`, CC BY 4.0. The subset is a runtime example, not the
  complete 39-region evaluation.
- **Salt-cavern data and HOA source:** the upstream repository has no explicit
  repository license in the frozen evidence. Its data and upstream source are
  not redistributed here; obtain them directly from the linked official source
  under its terms. The project-authored adapters are included.
- **Bedload:** the sample contains project-produced aggregate paired errors,
  not the original observational workbook. Obtain the original workbook from
  the paper/data source described in the experiment instructions.

Literature PDFs, full-text caches, private review records, login details and
production databases are not included.
