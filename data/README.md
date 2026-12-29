# Data provenance

- Name: Seeds
- Source: UCI Machine Learning Repository
- Dataset landing page: https://archive.ics.uci.edu/dataset/236/seeds
- Original ZIP: https://archive.ics.uci.edu/static/public/236/seeds.zip
- DOI: https://doi.org/10.24432/C5H30K
- Creators/citation: Charytanowicz, M., Niewczas, J., Kulczycki, P., Kowalski, P., & Lukasik, S. (2010). *Seeds* [Dataset]. UCI Machine Learning Repository.
- License: [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/), verified on the UCI landing page.
- Source fetched: December 29, 2026. Original text extracted from the ZIP without modification.
- Included file: `seeds_dataset.txt`, 9,300 bytes; SHA-256 `1f3f83c0d8485ae9148061389d19628607e3f5660e3d6f40ec9102fb398bb12f`.
- Rows: 210; columns: seven numeric measurements and numeric class (1, 2, 3; 70 each). Fields separated by whitespace. The last row has no newline. No header.
- Column order per UCI: area, perimeter, compactness (4π × area / perimeter²), kernel length, kernel width, asymmetry coefficient, kernel-groove length, class.
- The source reports soft X-ray measurements of kernels from three wheat varieties. No original images or independent lot/device identifiers are supplied.
- Changes: none to the data file. The model uses training-derived scaling and separate mathematical stress fixtures; predictions and metrics are derived analysis, not added observations.

The MIT license applies to the original code/documentation only, not the dataset.
