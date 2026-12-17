# Data

## Source

- **Site list and mine polygons:** Jasansky, S., Maus, V., Popa, M., and Wilbik, A. (2024). *Global ML-ready dataset for mining areas in satellite images*. Zenodo. <https://doi.org/10.5281/zenodo.14195737>. License: CC BY-SA 4.0. The polygons come from Maus et al. (2022) and Tang et al. (2023).
- **Imagery:** Sentinel-2 Level-2A from the [Microsoft Planetary Computer](https://planetarycomputer.microsoft.com/dataset/sentinel-2-l2a). Contains modified Copernicus Sentinel data (2017 to 2020).

1. Get `mining_area_data.gpkg` (see Source above) and put it in `data/`.
2. Install the packages in `requirements.txt`.
3. Run `python -m src.preprocess` from the repository root. 