"""Prepare MovieLens 100k into Arrow IPC tables + manifest.

Run from the repo root with:

    uv run --project python python/prepare_data.py

Outputs (in data/processed/ml-100k/):
  - ratings.arrow  (user: int32, item: int32, rating: float32,
                    timestamp: int64, split: string)
  - movies.arrow   (item: int32, title: string, genres: string,
                    release_date: string)
  - manifest.json  (counts, split metadata, SHA-256 checksums)
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.ipc as ipc


REPO_ROOT = Path(__file__).resolve().parents[1]
READ_COLUMNS = {
    "column0": "VARCHAR",
    "column1": "VARCHAR",
    "column2": "VARCHAR",
    "column3": "VARCHAR",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_arrow(path: Path, table: pa.Table) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with pa.OSFile(str(path), "wb") as sink:
        with ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)


def quote_sql_path(path: Path) -> str:
    return path.resolve().as_posix().replace("'", "''")


def _one(con: duckdb.DuckDBPyConnection, sql: str):
    rows = con.execute(sql).fetchall()
    return rows[0] if rows else None


def load_ratings(raw_dir: Path, test_fraction: float) -> tuple[pa.Table, dict]:
    ratings_file = raw_dir / "u.data"
    if not ratings_file.is_file():
        raise FileNotFoundError(f"missing {ratings_file}")

    src = quote_sql_path(ratings_file)
    con = duckdb.connect()
    con.execute(
        f"""
        CREATE TEMP TABLE raw AS
        SELECT
            CAST(column0 AS INTEGER) AS "user",
            CAST(column1 AS INTEGER) AS item,
            CAST(column2 AS FLOAT) AS rating,
            CAST(column3 AS BIGINT) AS timestamp
        FROM read_csv(
            '{src}',
            delim = '\t',
            header = false,
            quote = '',
            escape = '',
            columns = {json.dumps(READ_COLUMNS)}
        )
        """
    )

    n_rows = _one(con, "SELECT COUNT(*) FROM raw")[0]
    if n_rows == 0:
        raise ValueError("ratings table is empty")

    nulls = _one(
        con,
        """
        SELECT COUNT(*) FROM raw
        WHERE "user" IS NULL OR item IS NULL OR rating IS NULL OR timestamp IS NULL
        """,
    )[0]
    if nulls:
        raise ValueError(f"found {nulls} rows with null values")

    duplicates = _one(
        con,
        """
        SELECT COUNT(*) FROM (
            SELECT "user", item, COUNT(*) AS n FROM raw GROUP BY "user", item HAVING COUNT(*) > 1
        )
        """,
    )[0]
    if duplicates:
        raise ValueError(f"found {duplicates} duplicated (user, item) pairs")

    n_users, max_user, min_user = _one(
        con, 'SELECT COUNT(DISTINCT "user"), MAX("user"), MIN("user") FROM raw'
    )
    n_items, max_item, min_item = _one(
        con, "SELECT COUNT(DISTINCT item), MAX(item), MIN(item) FROM raw"
    )
    if min_user != 1 or n_users != max_user:
        raise ValueError(
            f"user ids must be contiguous 1..N (got min={min_user}, max={max_user}, distinct={n_users})"
        )
    if min_item != 1 or n_items != max_item:
        raise ValueError(
            f"item ids must be contiguous 1..N (got min={min_item}, max={max_item}, distinct={n_items})"
        )

    rating_min, rating_max = _one(con, "SELECT MIN(rating), MAX(rating) FROM raw")
    if rating_min < 1 or rating_max > 5:
        raise ValueError(f"ratings out of range 1..5: [{rating_min}, {rating_max}]")
    if not 0 < test_fraction < 1:
        raise ValueError(f"test_fraction must be in (0, 1), got {test_fraction}")

    train_frac = 1.0 - test_fraction
    con.execute(
        f"""
        CREATE TEMP TABLE labeled AS
        WITH counts AS (
            SELECT "user", COUNT(*) AS n FROM raw GROUP BY "user"
        ),
        ordered AS (
            SELECT
                r."user",
                r.item,
                r.rating,
                r.timestamp,
                c.n,
                ROW_NUMBER() OVER (
                    PARTITION BY r."user" ORDER BY r.timestamp, r.item
                ) AS rn
            FROM raw r
            JOIN counts c USING ("user")
        )
        SELECT
            "user",
            item,
            rating,
            timestamp,
            CASE
                WHEN rn <= GREATEST(1, CAST(FLOOR({train_frac} * n) AS INTEGER))
                THEN 'train'
                ELSE 'test'
            END AS split
        FROM ordered
        """
    )
    table = con.sql('SELECT * FROM labeled ORDER BY "user", timestamp, item').to_arrow_table()

    # Enforce stable Arrow types across platforms.
    schema = pa.schema(
        [
            ("user", pa.int32()),
            ("item", pa.int32()),
            ("rating", pa.float32()),
            ("timestamp", pa.int64()),
            ("split", pa.string()),
        ]
    )
    table = table.cast(schema)

    split_counts = con.execute(
        """
        SELECT split, COUNT(*) AS rows, COUNT(DISTINCT "user") AS users
        FROM labeled
        GROUP BY split
        ORDER BY split
        """
    ).fetchall()
    by_split = {name: {"rows": rows, "users": users} for name, rows, users in split_counts}

    if by_split.get("test", {}).get("rows", 0) == 0:
        raise ValueError("test split is empty; increase test_fraction or check the input")

    stats = {
        "n_rows": n_rows,
        "n_users": n_users,
        "n_items": n_items,
        "rating_min": rating_min,
        "rating_max": rating_max,
        "duplicates": duplicates,
        "train_rows": by_split.get("train", {}).get("rows", 0),
        "test_rows": by_split.get("test", {}).get("rows", 0),
        "train_users": by_split.get("train", {}).get("users", 0),
        "test_users": by_split.get("test", {}).get("users", 0),
        "test_fraction": test_fraction,
    }
    return table, stats


def load_movies(raw_dir: Path, n_items: int) -> tuple[pa.Table, dict]:
    items_file = raw_dir / "u.item"
    genres_file = raw_dir / "u.genre"
    if not items_file.is_file():
        raise FileNotFoundError(f"missing {items_file}")
    if not genres_file.is_file():
        raise FileNotFoundError(f"missing {genres_file}")

    genre_pairs = []
    for line in genres_file.read_text(encoding="latin-1").splitlines():
        line = line.strip()
        if not line:
            continue
        name, idx = line.split("|")
        genre_pairs.append((int(idx), name))
    genre_names = [name for _, name in sorted(genre_pairs)]

    rows = []
    for line in items_file.read_text(encoding="latin-1").splitlines():
        if not line.strip():
            continue
        fields = line.split("|")
        if len(fields) < 5 + len(genre_names):
            raise ValueError(f"unexpected u.item row with {len(fields)} fields")
        item = int(fields[0])
        title = fields[1].strip()
        release_date = fields[2].strip()
        flags = fields[5 : 5 + len(genre_names)]
        genres = [name for name, flag in zip(genre_names, flags) if flag == "1"]
        rows.append(
            {
                "item": item,
                "title": title,
                "genres": ", ".join(genres),
                "release_date": release_date,
            }
        )

    rows.sort(key=lambda r: r["item"])
    if len(rows) != n_items or [r["item"] for r in rows] != list(range(1, n_items + 1)):
        raise ValueError(f"expected items 1..{n_items} in u.item, got {len(rows)} rows")

    schema = pa.schema(
        [
            ("item", pa.int32()),
            ("title", pa.string()),
            ("genres", pa.string()),
            ("release_date", pa.string()),
        ]
    )
    table = pa.Table.from_pylist(rows, schema=schema)
    return table, {"n_movies": len(rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=REPO_ROOT / "data" / "raw" / "ml-100k",
        help="directory with u.data, u.item, u.genre",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "data" / "processed" / "ml-100k",
        help="output directory for Arrow files and manifest.json",
    )
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=0.2,
        help="chronological per-user test fraction (default: 0.2)",
    )
    args = parser.parse_args()

    ratings, rating_stats = load_ratings(args.raw_dir, args.test_fraction)
    movies, movie_stats = load_movies(args.raw_dir, rating_stats["n_items"])

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ratings_path = out_dir / "ratings.arrow"
    movies_path = out_dir / "movies.arrow"
    write_arrow(ratings_path, ratings)
    write_arrow(movies_path, movies)

    raw_files = ["u.data", "u.item", "u.genre"]
    processed_files = [ratings_path, movies_path]

    manifest = {
        "dataset": "MovieLens 100k",
        "source": "https://grouplens.org/datasets/movielens/100k/",
        "format": "Arrow IPC file (.arrow)",
        "raw_dir": str(args.raw_dir.relative_to(REPO_ROOT))
        if args.raw_dir.resolve().is_relative_to(REPO_ROOT)
        else str(args.raw_dir),
        "processed_dir": str(out_dir.relative_to(REPO_ROOT))
        if out_dir.resolve().is_relative_to(REPO_ROOT)
        else str(out_dir),
        "split": {
            "method": "per-user chronological holdout",
            "order_columns": ["timestamp", "item"],
            "test_fraction": args.test_fraction,
            "train_rows": rating_stats["train_rows"],
            "test_rows": rating_stats["test_rows"],
            "train_users": rating_stats["train_users"],
            "test_users": rating_stats["test_users"],
        },
        "stats": {
            "n_ratings": rating_stats["n_rows"],
            "n_users": rating_stats["n_users"],
            "n_items": rating_stats["n_items"],
            "n_movies": movie_stats["n_movies"],
            "rating_min": rating_stats["rating_min"],
            "rating_max": rating_stats["rating_max"],
            "duplicates": rating_stats["duplicates"],
        },
        "files": {
            **{
                str(path.name): {
                    "rows": rating_stats["n_rows"] if path.name == "ratings.arrow" else movie_stats["n_movies"],
                    "sha256": sha256(path),
                }
                for path in processed_files
            }
        },
        "raw_sha256": {
            name: sha256(args.raw_dir / name)
            for name in raw_files
            if (args.raw_dir / name).is_file()
        },
        "versions": {
            "python": ".".join(map(str, __import__("sys").version_info[:3])),
            "duckdb": duckdb.__version__,
            "pyarrow": pa.__version__,
        },
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(
        f"Prepared {rating_stats['n_rows']} ratings | "
        f"{rating_stats['n_users']} users x {rating_stats['n_items']} items"
    )
    print(
        f"Split: train={rating_stats['train_rows']} rows / "
        f"test={rating_stats['test_rows']} rows "
        f"(test_fraction={args.test_fraction})"
    )
    print(f"Wrote {ratings_path}")
    print(f"Wrote {movies_path}")
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
