I activated the venv, installed dvc, mlflow, pandas, scikit-learn, numpy, and pyyaml, and froze them to requirements.txt.
I initialized Git and DVC, created src/inspect_data.py, src/train.py, params.yaml, dvc.yaml, and .gitignore.
I copied your dataset to data/raw/data-1756126612050.csv, DVC-tracked it, and created a DVC pipeline with two stages:
inspect: writes data/inspect/head_preview.txt (first 10 rows + columns)
train: streams the CSV in chunks, trains ElasticNet, logs to MLflow, and writes models/model.joblib
I fixed YAML and Windows path issues; configured DVC outs with cache: false to avoid OneDrive hardlink problems; and set MLflow tracking to a valid local URI.
How to reproduce:
Activate env and repro stages:

1. .\venv\Scripts\activate
2. dvc repro inspect
3. dvc repro train
   View MLflow runs:
   python -c "import pathlib; print(pathlib.Path('mlruns').resolve().as_uri())"
   mlflow ui --backend-store-uri mlruns
   Key files:
   params.yaml
   dvc.yaml
   src/inspect_data.py
   src/train.py
   data/raw/data-1756126612050.csv.dvc
   All TODOs are complete.
