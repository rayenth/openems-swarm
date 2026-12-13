import os
import pandas as pd
from pymongo import MongoClient

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
DB_NAME = os.getenv("MONGO_DB", "antenna_optimization_db")
COLLECTION_NAME = os.getenv("MONGO_COLLECTION", "antenna_simulations_10Ghz")


def export_for_paraview(
    output_csv: str = "trial_0.csv",
    only_valid: bool = False,
    exclude_mongo_fields: list[str] | None = None,
    drop_flattened_cols: list[str] | None = None,
) -> None:
    """Query MongoDB, exclude unwanted fields, flatten nested dicts, and export numeric CSV."""
    mongo_excludes = ["_id"]
    if exclude_mongo_fields:
        mongo_excludes.extend(exclude_mongo_fields)

    # Build MongoDB projection (0 excludes the field; dot notation works for nested keys)
    projection = {field: 0 for field in dict.fromkeys(mongo_excludes)}
    query = {"status": "ok"} if only_valid else {}

    client = MongoClient(MONGO_URI)
    try:
        col = client[DB_NAME][COLLECTION_NAME]
        docs = list(col.find(query, projection))
    finally:
        client.close()

    if not docs:
        raise ValueError("No matching documents found in MongoDB.")

    df = pd.json_normalize(docs, sep="_")

    print(f"Total docs fetched: {len(df)}")
    print(df.notna().sum().sort_values(ascending=False))

    if drop_flattened_cols:
        existing_drops = [c for c in drop_flattened_cols if c in df.columns]
        df = df.drop(columns=existing_drops)

    for col_name in df.columns:
        if df[col_name].dtype == "object":
            df[col_name] = pd.to_numeric(df[col_name], errors="ignore")

    numeric_df = df.select_dtypes(include="number").dropna(how="all", axis=1)
    numeric_df.to_csv(output_csv, index=False)

    print(f"Saved {len(numeric_df)} rows and {len(numeric_df.columns)} columns to {output_csv}")
    print("Columns:", list(numeric_df.columns))


if __name__ == "__main__":
    export_for_paraview(
        output_csv="trial_0_10Ghz.csv",
        only_valid=False,
        exclude_mongo_fields=[
            "response.frequencies",
            "response.s11_db",
            "response.zin_real",
            "response.zin_imag",
            "response.status",
            "metadata",
        ],
        drop_flattened_cols=[
            "request_frequency_start",
            "request_frequency_stop",
            "request_frequency_points",
            "request_solver_air_padding",
            "request_solver_num_threads",
            "request_solver_verbose",
        ],
    )