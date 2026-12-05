# data/

Everything here except this file is gitignored.

- `raw/`: cached Companies House API responses (one JSON file per request). Never commit.
- `processed/`: detector outputs such as `clusters.json`. Never commit outputs built from real data.
- `synthetic/<preset>/`: generated datasets (`dataset.json`, `labels.json`), one folder per preset
  (`default`, `realistic`). Reproducible from `ringdetect synth --preset <name>` with the seed in
  `configs/default.yaml`.
