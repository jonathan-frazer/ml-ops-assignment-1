import os


def ensure_dirs() -> None:
	for path in ["data/raw", "data/inspect", "models"]:
		os.makedirs(path, exist_ok=True)




