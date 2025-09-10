import argparse
import pandas as pd
from utils import ensure_dirs


def read_head(csv_path: str, n_rows: int = 10) -> pd.DataFrame:
	# Read only first n rows to understand structure without loading full file
	return pd.read_csv(csv_path, nrows=n_rows)


def main() -> None:
	parser = argparse.ArgumentParser()
	parser.add_argument("--csv", required=True, help="Path to the dataset CSV")
	parser.add_argument("--n", type=int, default=10, help="Number of rows to preview")
	args = parser.parse_args()

	ensure_dirs()
	df = read_head(args.csv, n_rows=args.n)
	preview_path = "data/inspect/head_preview.txt"
	with open(preview_path, "w", encoding="utf-8") as f:
		f.write(df.head(args.n).to_string(index=False))
		f.write("\n\nColumns: " + ", ".join(list(df.columns)))
	print(df.head(args.n))
	print("\nColumns:", list(df.columns))


if __name__ == "__main__":
	main()


