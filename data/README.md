# data/

Everything here except this file is gitignored.

- `raw/`: cached Companies House API responses (one JSON file per request). Never commit.
- `processed/`: detector outputs such as `clusters.json`. Never commit outputs built from real data.
- `synthetic/`: generated datasets. Reproducible from `make synth` with the seed in `configs/default.yaml`.
