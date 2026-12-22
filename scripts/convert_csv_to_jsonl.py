import csv
import gzip
import json
from pathlib import Path

source = Path("data/raw/video_games_2023/Video_Games.csv")
destination = Path("data/raw/video_games_2023/Video_Games.jsonl.gz")

required = ["user_id", "parent_asin", "rating", "timestamp"]

destination.parent.mkdir(parents=True, exist_ok=True)

rows = 0

with source.open("r", encoding="utf-8", newline="") as csv_file:
    reader = csv.DictReader(csv_file)

    if not set(required).issubset(reader.fieldnames or []):
        raise ValueError(f"Unexpected CSV columns: {reader.fieldnames}")

    with gzip.open(destination, "wt", encoding="utf-8") as jsonl_file:
        for row in reader:
            record = {
                "user_id": row["user_id"],
                "parent_asin": row["parent_asin"],
                "rating": float(row["rating"]),
                "timestamp": int(row["timestamp"]),
            }
            jsonl_file.write(json.dumps(record) + "\n")
            rows += 1

print(f"Conversion complete: {rows:,} records")
print(f"Output: {destination}")
