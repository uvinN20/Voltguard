
import os
import importlib

try:
    duckdb = importlib.import_module("duckdb")
except ModuleNotFoundError as exc:
    if exc.name != "duckdb":
        raise
    raise ModuleNotFoundError(
        "The 'duckdb' package is required. Install it with: "
        "python -m pip install duckdb"
    ) from exc


# ==========================================
# STEP 1: DEFINE FILE PATHS
# ==========================================

inverter_file = (
    "data/remove_duplicates/inverter_1_data_set_1/"
    "inverter_1_with_faults_removed_duplicates.csv"
)

environment_file = (
    "data/processed/environmental_data_set/"
    "environmental_measurements_7s_mean.csv"
)

output_file = (
    "data/processed/merged_data_set/"
    "inverter_1_environmental_merged.csv"
)

database_file = "data/processed/merged_data_set/merge_work.duckdb"

# Create output directory
os.makedirs(os.path.dirname(output_file), exist_ok=True)


# ==========================================
# STEP 2: CHECK INPUT FILES
# ==========================================

if not os.path.exists(inverter_file):
    raise FileNotFoundError(
        f"Inverter dataset not found: {inverter_file}"
    )

if not os.path.exists(environment_file):
    raise FileNotFoundError(
        f"Environmental dataset not found: {environment_file}"
    )

print("Both input datasets found successfully!")


# ==========================================
# STEP 3: CONNECT TO DUCKDB
# ==========================================

con = duckdb.connect(database_file)


def sql_path(path):
    return "'" + path.replace("\\", "/").replace("'", "''") + "'"


try:

    con.execute("SET memory_limit = '8GB'")
    con.execute("SET threads = 4")

    # ==========================================
    # STEP 4: LOAD INVERTER 1 DATASET
    # ==========================================

    # ==========================================
# STEP 4: LOAD INVERTER 1 DATASET
# ==========================================

    print("\nLoading Inverter 1 dataset...")

    con.execute("""
        DROP VIEW IF EXISTS inverter_data;
        DROP TABLE IF EXISTS inverter_data;
    """)

    con.execute(f"""
        CREATE TABLE inverter_data AS

        SELECT
            * EXCLUDE (ordinality),
            ordinality AS row_number

        FROM read_csv_auto(
            {sql_path(inverter_file)},
            header = true
        ) WITH ORDINALITY
    """)

    print("Inverter 1 dataset loaded successfully!")

    # ==========================================
    # STEP 5: LOAD ENVIRONMENTAL DATASET
    # ==========================================

    # ==========================================
# STEP 5: LOAD ENVIRONMENTAL DATASET
# ==========================================

    print("\nLoading environmental mean dataset...")

    con.execute("""
        DROP VIEW IF EXISTS environmental_data;
        DROP TABLE IF EXISTS environmental_data;
    """)

    con.execute(f"""
        CREATE TABLE environmental_data AS

        SELECT
            * EXCLUDE (ordinality),
            ordinality AS row_number

        FROM read_csv_auto(
            {sql_path(environment_file)},
            header = true
        ) WITH ORDINALITY
    """)

    print("Environmental dataset loaded successfully!")

    # ==========================================
    # STEP 6: CHECK ROW COUNTS
    # ==========================================

    print("\n========== ROW COUNT VALIDATION ==========")

    inverter_count = con.execute("""
        SELECT COUNT(*)
        FROM inverter_data
    """).fetchone()[0]

    environmental_count = con.execute("""
        SELECT COUNT(*)
        FROM environmental_data
    """).fetchone()[0]

    print("Inverter 1 rows:", f"{inverter_count:,}")
    print("Environmental rows:", f"{environmental_count:,}")

    # Select the smaller dataset's row count
    merge_count = min(inverter_count, environmental_count)

    print("\nRows selected for merging:", f"{merge_count:,}")

    # Calculate additional rows
    inverter_removed = inverter_count - merge_count
    environmental_removed = environmental_count - merge_count

    print("Additional Inverter rows removed:",
          f"{inverter_removed:,}")

    print("Additional Environmental rows removed:",
          f"{environmental_removed:,}")

    if merge_count == 0:
        raise ValueError(
            "One or both datasets are empty. Cannot merge."
        )

    # ==========================================
    # STEP 7: MERGE DATASETS ROW BY ROW
    # ==========================================

    print("\nMerging datasets row by row...")

    con.execute(f"""
        COPY (

            SELECT

                -- Keep all original Inverter 1 columns
                i.* EXCLUDE (row_number),

                -- Add environmental mean values
                e.DTI_mean_7s,
                e.GTI_mean_7s,
                e.TA_mean_7s,
                e.TPV_mean_7s

            FROM inverter_data i

            INNER JOIN environmental_data e
                ON i.row_number = e.row_number

            WHERE i.row_number <= {merge_count}

            ORDER BY i.row_number

        )

        TO {sql_path(output_file)}
        (FORMAT CSV, HEADER TRUE)
    """)

    print("Dataset merging completed successfully!")

    # ==========================================
    # STEP 8: VERIFY MERGED DATASET
    # ==========================================

    print("\n========== MERGE VERIFICATION ==========")

    result = con.execute(f"""
        SELECT
            COUNT(*) AS total_rows,

            COUNT(DTI_mean_7s) AS valid_DTI,
            COUNT(GTI_mean_7s) AS valid_GTI,
            COUNT(TA_mean_7s) AS valid_TA,
            COUNT(TPV_mean_7s) AS valid_TPV

        FROM read_csv_auto(
            {sql_path(output_file)},
            header = true
        )
    """).fetchone()

    print("Total merged records:", f"{result[0]:,}")

    print("\nValid environmental mean values:")
    print("DTI:", f"{result[1]:,}")
    print("GTI:", f"{result[2]:,}")
    print("TA: ", f"{result[3]:,}")
    print("TPV:", f"{result[4]:,}")

    # ==========================================
    # STEP 9: DISPLAY FIRST FIVE RECORDS
    # ==========================================

    print("\n========== MERGED DATASET SAMPLE ==========")

    sample = con.execute(f"""
        SELECT *
        FROM read_csv_auto(
            {sql_path(output_file)},
            header = true
        )
        LIMIT 5
    """).fetchdf()

    print(sample.to_string(index=False))

    # ==========================================
    # STEP 10: FINAL SUMMARY
    # ==========================================

    print("\n========== FINAL SUMMARY ==========")

    print("Original Inverter rows:",
          f"{inverter_count:,}")

    print("Original Environmental rows:",
          f"{environmental_count:,}")

    print("Final merged rows:",
          f"{result[0]:,}")

    print("Inverter rows removed:",
          f"{inverter_removed:,}")

    print("Environmental rows removed:",
          f"{environmental_removed:,}")

    print("\nOutput file:", output_file)

    print("\n==========================================")
    print("DATASET MERGING COMPLETED SUCCESSFULLY!")
    print("==========================================")

finally:
    con.close()
