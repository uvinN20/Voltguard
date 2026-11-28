
import os
import duckdb

# ==========================================
# STEP 1: DEFINE INPUT AND OUTPUT FILES
# ==========================================

input_file = (
    "data/remove_duplicates/environmental_data_set/"
    "environmental_measurements_removed_duplicates.csv"
)

output_file = (
    "data/processed/environmental_data_set/"
    "environmental_measurements_7s_mean.csv"
)

# Create output directory if it does not exist
os.makedirs(os.path.dirname(output_file), exist_ok=True)

# Normalize file paths
input_path = input_file.replace("\\", "/")
output_path = output_file.replace("\\", "/")


# ==========================================
# STEP 2: CONNECT TO DUCKDB
# ==========================================

con = duckdb.connect("data/environmental_processing.duckdb")

try:
    con.execute("SET memory_limit = '8GB'")
    con.execute("SET threads = 4")

    # ==========================================
    # STEP 3: LOAD ENVIRONMENTAL DATA
    # ==========================================

    con.execute(f"""
        CREATE OR REPLACE TABLE environmental_data AS
        SELECT
            TRY_CAST("time" AS TIMESTAMPTZ) AS time,
            TRY_CAST(DTI AS DOUBLE) AS DTI,
            TRY_CAST(GTI AS DOUBLE) AS GTI,
            TRY_CAST(TA AS DOUBLE) AS TA,
            TRY_CAST(TPV AS DOUBLE) AS TPV
        FROM read_csv_auto(
            '{input_path}',
            header = true
        )
    """)

    print("Environmental dataset loaded successfully!")

    # ==========================================
    # STEP 4: CHECK INVALID TIMESTAMPS
    # ==========================================

    invalid_timestamps = con.execute("""
        SELECT COUNT(*)
        FROM environmental_data
        WHERE time IS NULL
    """).fetchone()[0]

    if invalid_timestamps > 0:
        raise ValueError(
            f"Found {invalid_timestamps} invalid timestamps. "
            "Please inspect the input CSV."
        )

    # Check whether the dataset contains records
    total_records = con.execute("""
        SELECT COUNT(*)
        FROM environmental_data
    """).fetchone()[0]

    if total_records == 0:
        raise ValueError("The environmental dataset is empty.")

    initial_shape = (
        total_records,
        len(con.execute("DESCRIBE environmental_data").fetchall())
    )

    # ==========================================
    # STEP 5: SORT DATA AND FIND FIRST TIMESTAMP
    # ==========================================

    con.execute("""
        CREATE OR REPLACE TABLE environmental_sorted AS
        SELECT *
        FROM environmental_data
        ORDER BY time
    """)

    first_timestamp = con.execute("""
        SELECT MIN(time)
        FROM environmental_sorted
    """).fetchone()[0]

    print("First timestamp:", first_timestamp)

    # ==========================================
    # STEP 6: DIVIDE DATA INTO NON-OVERLAPPING
    #         7-SECOND INTERVALS
    # ==========================================

    con.execute("""
        CREATE OR REPLACE TABLE environmental_bucketed AS

        WITH first_time AS (
            SELECT MIN(time) AS start_time
            FROM environmental_sorted
        )

        SELECT
            e.time,
            e.DTI,
            e.GTI,
            e.TA,
            e.TPV,

            FLOOR(
                (EPOCH(e.time) - EPOCH(f.start_time)) / 7
            )::BIGINT AS bucket_id

        FROM environmental_sorted e
        CROSS JOIN first_time f
    """)

    print("Data divided into 7-second intervals!")

    # ==========================================
    # STEP 7: CALCULATE MEAN FOR EACH INTERVAL
    # ==========================================

    con.execute("""
        CREATE OR REPLACE TABLE environmental_7s_mean AS

        WITH first_time AS (
            SELECT MIN(time) AS start_time
            FROM environmental_sorted
        )

        SELECT
            f.start_time + 
                b.bucket_id * INTERVAL '7 seconds' AS time,

            AVG(b.DTI) AS DTI_mean_7s,
            AVG(b.GTI) AS GTI_mean_7s,
            AVG(b.TA) AS TA_mean_7s,
            AVG(b.TPV) AS TPV_mean_7s

        FROM environmental_bucketed b
        CROSS JOIN first_time f

        GROUP BY
            b.bucket_id,
            f.start_time

        ORDER BY b.bucket_id
    """)

    print("7-second mean calculations completed!")

    # ==========================================
    # STEP 8: EXPORT ONLY AGGREGATED MEAN DATA
    # ==========================================

    con.execute(f"""
        COPY environmental_7s_mean
        TO '{output_path}'
        (FORMAT CSV, HEADER TRUE)
    """)

    print("\nAggregated dataset exported successfully!")

    # ==========================================
    # STEP 9: DISPLAY OUTPUT INFORMATION
    # ==========================================

    summary = con.execute("""
        SELECT
            COUNT(*) AS total_7s_intervals,
            MIN(time) AS first_interval,
            MAX(time) AS last_interval
        FROM environmental_7s_mean
    """).fetchone()

    print("\n========== PROCESSING SUMMARY ==========")
    print("Initial dataset shape:", initial_shape)
    print("Original records:", total_records)
    print("Aggregated 7-second intervals:", summary[0])
    print("First interval:", summary[1])
    print("Last interval:", summary[2])
    print("Output file:", output_file)

    print("\n========== FIRST 5 AGGREGATED RECORDS ==========")

    result = con.execute("""
        SELECT *
        FROM environmental_7s_mean
        LIMIT 5
    """).fetchdf()

    print(result)

finally:
    con.close()