
import os
import numpy as np
import pandas as pd

# ============================================================
# STEP 1: DEFINE FILE PATHS AND PARAMETERS
# ============================================================

input_file = (
    "data/processed/merged_data_set/"
    "inverter_1_environmental_merged.csv"
)

output_file = (
    "data/processed/merged_data_set/new_features/"
    "inverter_1_fault_new_features.csv"
)

threshold_output = (
    "data/processed/merged_data_set/new_features/"
    "inverter_1_feature_thresholds.csv"
)

MIN_DC_POWER = 1
MIN_GTI = 1

EXPECTED_INTERVAL_SECONDS = 7
GAP_TOLERANCE_SECONDS = 1

# Illustrative monitoring threshold only.
# Replace with the applicable manufacturer's specification.
PV_MAX_TEMPERATURE = 85.0

os.makedirs(os.path.dirname(output_file), exist_ok=True)


# ============================================================
# STEP 2: LOAD DATASET
# ============================================================

df = pd.read_csv(input_file)

print("Dataset loaded successfully!")
print("Original dataset shape:", df.shape)

df.columns = df.columns.str.strip()


# ============================================================
# STEP 3: CHECK REQUIRED COLUMNS
# ============================================================

required_columns = [
    "time",
    "Fault",
    "Ia", "Ig", "Eg", "Fg", "Pg", "Va", "Vg",
    "GTI_mean_7s",
    "DTI_mean_7s",
    "TA_mean_7s",
    "TPV_mean_7s"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


# ============================================================
# STEP 4: CONVERT DATA TYPES
# ============================================================

df["time"] = pd.to_datetime(
    df["time"],
    errors="coerce",
    utc=True
)

numeric_columns = [
    "Fault",
    "Ia", "Ig", "Eg", "Fg", "Pg", "Va", "Vg",
    "GTI_mean_7s",
    "DTI_mean_7s",
    "TA_mean_7s",
    "TPV_mean_7s"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

df = df.dropna(subset=["time"]).copy()

df = df.sort_values("time").reset_index(drop=True)

print("Data types converted successfully!")


# ============================================================
# STEP 5: REMOVE DUPLICATE TIMESTAMPS
# ============================================================

duplicate_count = df["time"].duplicated().sum()

print("Duplicate timestamps:", duplicate_count)

if duplicate_count > 0:
    df = df.drop_duplicates(
        subset=["time"],
        keep="first"
    ).reset_index(drop=True)


# ============================================================
# STEP 6: ENVIRONMENTAL FEATURE ALIASES
# ============================================================

df["GTI"] = df["GTI_mean_7s"]
df["DTI"] = df["DTI_mean_7s"]
df["TA"] = df["TA_mean_7s"]
df["TPV"] = df["TPV_mean_7s"]

# ============================================================
# REMOVE ORIGINAL ENVIRONMENTAL MEAN COLUMNS
# ============================================================

columns_to_remove = [
    "GTI_mean_7s",
    "DTI_mean_7s",
    "TA_mean_7s",
    "TPV_mean_7s"
]

df.drop(
    columns=columns_to_remove,
    errors="ignore",
    inplace=True
)

# ============================================================
# STEP 7: ELECTRICAL FEATURES
# ============================================================

# DC power
df["P_DC"] = df["Va"] * df["Ia"]

# DC-to-AC conversion ratio
df["Conversion_Ratio"] = np.where(
    df["P_DC"] > MIN_DC_POWER,
    df["Pg"] / df["P_DC"],
    np.nan
)

# DC-AC power difference
df["DC_AC_Difference"] = (
    df["P_DC"] - df["Pg"]
)

# Apparent power proxy
df["S"] = df["Vg"] * df["Ig"]

df["AC_Apparent_Power_Ratio"] = np.where(
    df["S"] > 0,
    df["Pg"] / df["S"],
    np.nan
)


# ============================================================
# TIME-BASED SEGMENTATION
# ============================================================

# Convert time into datetime
df["time"] = pd.to_datetime(
    df["time"],
    utc=True,
    errors="coerce"
)

# Sort records chronologically
df = df.sort_values("time").reset_index(drop=True)

# Calculate time differences
time_difference = (
    df["time"].diff().dt.total_seconds()
)

# Identify continuous intervals
continuous_interval = np.isclose(
    time_difference,
    EXPECTED_INTERVAL_SECONDS,
    atol=GAP_TOLERANCE_SECONDS
)

# Create segment IDs
df["_segment_id"] = (
    (~continuous_interval).cumsum()
)


# ============================================================
# CONSECUTIVE RECORD CHANGES
# ============================================================

df["Power_Step"] = (
    df.groupby("_segment_id")["Pg"].diff()
)

df["PV_Voltage_Step"] = (
    df.groupby("_segment_id")["Va"].diff()
)

df["PV_Current_Step"] = (
    df.groupby("_segment_id")["Ia"].diff()
)


# ============================================================
# ABSOLUTE CHANGES
# ============================================================

df["Power_Step_Abs"] = df["Power_Step"].abs()

df["PV_Voltage_Step_Abs"] = df["PV_Voltage_Step"].abs()

df["PV_Current_Step_Abs"] = df["PV_Current_Step"].abs()

# Trailing mean
df["Trailing_Mean_AC_Power"] = (
    df.groupby("_segment_id")["Pg"]
    .transform(
        lambda x: x.rolling(
            window=3,
            min_periods=3
        ).mean()
    )
)

# Trailing standard deviation
df["Trailing_AC_Variability"] = (
    df.groupby("_segment_id")["Pg"]
    .transform(
        lambda x: x.rolling(
            window=3,
            min_periods=3
        ).std()
    )
)

df["DC_Current_Variation"] = (
    df.groupby("_segment_id")["Ia"]
    .transform(
        lambda x: x.rolling(
            window=3,
            min_periods=3
        ).std()
    )
)


# ============================================================
# STEP 9: ENVIRONMENTAL AND PERFORMANCE FEATURES
# ============================================================

df["Diffuse_Sunlight_Ratio"] = np.where(
    df["GTI"] > MIN_GTI,
    df["DTI"] / df["GTI"],
    np.nan
)

df["Direct_Sunlight_Component"] = (
    df["GTI"] - df["DTI"]
)

df["Power_per_Irradiance"] = np.where(
    df["GTI"] > MIN_GTI,
    df["Pg"] / df["GTI"],
    np.nan
)

df["DC_Power_per_Irradiance"] = np.where(
    df["GTI"] > MIN_GTI,
    df["P_DC"] / df["GTI"],
    np.nan
)


# ============================================================
# STEP 10: PV PANEL THERMAL FEATURES
# ============================================================

# 1. Temperature difference between PV module and ambient air
df["Temperature_Difference"] = (
    df["TPV"] - df["TA"]
)

# 2. Temperature difference relative to irradiance
df["Temperature_per_Irradiance"] = np.where(
    df["GTI"] > MIN_GTI,
    df["Temperature_Difference"] / df["GTI"],
    np.nan
)

# 3. High PV panel temperature indicator
df["High_PV_Temperature"] = np.where(
    df["TPV"].notna(),
    (df["TPV"] > PV_MAX_TEMPERATURE).astype(int),
    np.nan
)

# 4. High temperature difference indicator
# Statistical threshold will be calculated later.
# Do not assign a fixed temperature-difference limit here.


# ============================================================
# STEP 11: FEATURES FOR THRESHOLD CALCULATION
# ============================================================

features_to_threshold = [

    # Electrical measurements
    "Ia",
    "Ig",
    "Fg",
    "Pg",
    "Va",
    "Vg",

    # Electrical calculated features
    "P_DC",
    "Conversion_Ratio",
    "DC_AC_Difference",
    "AC_Apparent_Power_Ratio",

    # Time-based features
    "Power_Step",
    "Power_Step_Abs",
    "PV_Voltage_Step",
    "PV_Voltage_Step_Abs",
    "PV_Current_Step",
    "PV_Current_Step_Abs",
    "Trailing_Mean_AC_Power",
    "Trailing_AC_Variability",
    "DC_Current_Variation",

    # Environmental features
    "GTI",
    "DTI",
    "TA",
    "TPV",
    "Diffuse_Sunlight_Ratio",
    "Direct_Sunlight_Component",

    # Performance features
    "Power_per_Irradiance",
    "DC_Power_per_Irradiance",

    # Thermal features
    "Temperature_Difference",
    "Temperature_per_Irradiance"
]


# ============================================================
# STEP 12: CALCULATE STATISTICAL THRESHOLDS
# ============================================================

thresholds = {}

for feature in features_to_threshold:

    values = (
        df[feature]
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )

    if values.empty:
        print("Warning: No valid values:", feature)
        continue

    Q1 = values.quantile(0.25)
    Median = values.quantile(0.50)
    Q3 = values.quantile(0.75)

    IQR = Q3 - Q1

    Lower_Threshold = Q1 - 1.5 * IQR
    Upper_Threshold = Q3 + 1.5 * IQR

    thresholds[feature] = {
        "Q1": Q1,
        "Median": Median,
        "Q3": Q3,
        "IQR": IQR,
        "Lower_Threshold": Lower_Threshold,
        "Upper_Threshold": Upper_Threshold
    }

threshold_df = pd.DataFrame(thresholds).T

threshold_df.index.name = "Feature"

threshold_df.to_csv(threshold_output)

print("\nSTATISTICAL THRESHOLDS")
print(threshold_df)

print("\nThreshold file saved:", threshold_output)


# ============================================================
# STEP 13: THRESHOLD COMPARISON FUNCTIONS
# ============================================================

def below(feature, threshold_type="Lower_Threshold"):

    return (
        df[feature] < thresholds[feature][threshold_type]
    ).fillna(False)


def above(feature, threshold_type="Upper_Threshold"):

    return (
        df[feature] > thresholds[feature][threshold_type]
    ).fillna(False)


def outside(feature):

    return (
        below(feature, "Lower_Threshold")
        |
        above(feature, "Upper_Threshold")
    )


def count_evidence(*conditions):

    evidence = pd.concat(
        conditions,
        axis=1
    )

    return evidence.sum(axis=1)


# ============================================================
# STEP 14: GRID CONDITION
# ============================================================

grid_abnormal = (
    outside("Vg")
    |
    outside("Fg")
)

grid_normal = ~grid_abnormal


# ============================================================
# STEP 15: INVERTER FAULT CLASSIFICATION
# ============================================================

# INV-01: Possible low AC power output

inv01_evidence = count_evidence(
    below("Power_Step", "Q1"),
    above("Trailing_Mean_AC_Power", "Q3"),
    above("GTI", "Median"),
    below("Power_per_Irradiance", "Q1"),
    below("Conversion_Ratio", "Q1")
)

inv01 = (
    below("Pg", "Q1")
    &
    above("P_DC", "Median")
    &
    grid_normal
    &
    (inv01_evidence >= 2)
)


# INV-02: Possible low conversion performance

inv02_evidence = count_evidence(
    above("DC_AC_Difference", "Q3"),
    below("AC_Apparent_Power_Ratio", "Q1"),
    below("Power_per_Irradiance", "Q1"),
    below("Pg", "Q1"),
    above("P_DC", "Median")
)

inv02 = (
    below("Conversion_Ratio", "Q1")
    &
    grid_normal
    &
    (inv02_evidence >= 2)
)


# INV-03: Possible DC-AC power mismatch

inv03_evidence = count_evidence(
    below("Conversion_Ratio", "Q1"),
    below("AC_Apparent_Power_Ratio", "Q1"),
    below("Power_per_Irradiance", "Q1"),
    below("Pg", "Q1"),
    above("P_DC", "Median")
)

inv03 = (
    above("DC_AC_Difference", "Q3")
    &
    grid_normal
    &
    (inv03_evidence >= 2)
)


# INV-04: Possible unstable AC output

inv04_evidence = count_evidence(
    above("Power_Step_Abs", "Q3"),
    above("Trailing_AC_Variability", "Q3"),
    above("DC_Current_Variation", "Q3"),
    above("PV_Current_Step_Abs", "Q3"),
    above("PV_Voltage_Step_Abs", "Q3")
)

inv04 = (
    (
        above("Power_Step_Abs", "Q3")
        |
        above("Trailing_AC_Variability", "Q3")
    )
    &
    grid_normal
    &
    (inv04_evidence >= 2)
)

df["inverter_fault"] = np.select(
    [inv01, inv02, inv03, inv04],
    [1.1, 1.2, 1.3, 1.4],
    default=1.0
)


# ============================================================
# STEP 16: PV PANEL / ARRAY FAULT CLASSIFICATION
# ============================================================

# PV-01: Possible low PV output

pv01_evidence = count_evidence(
    below("Ia", "Q1"),
    below("DC_Power_per_Irradiance", "Q1"),
    below("Va", "Q1"),
    below("Pg", "Q1"),
    below("Conversion_Ratio", "Q1")
)

pv01 = (
    below("P_DC", "Q1")
    &
    above("GTI", "Median")
    &
    (pv01_evidence >= 2)
)


# PV-02: Possible PV voltage abnormality

pv02 = outside("Va")


# PV-03: Possible PV electrical instability

pv03_evidence = count_evidence(
    above("PV_Voltage_Step_Abs", "Q3"),
    below("P_DC", "Q1"),
    below("Ia", "Q1"),
    below("DC_Power_per_Irradiance", "Q1"),
    above("PV_Current_Step_Abs", "Q3")
)

pv03 = (
    outside("Va")
    &
    (pv03_evidence >= 2)
)


# PV-04: Possible PV current / voltage instability

pv04_evidence = count_evidence(
    above("PV_Current_Step_Abs", "Q3"),
    above("PV_Voltage_Step_Abs", "Q3"),
    above("DC_Current_Variation", "Q3"),
    above("Power_Step_Abs", "Q3"),
    above("Trailing_AC_Variability", "Q3")
)

pv04 = (
    (
        above("PV_Current_Step_Abs", "Q3")
        |
        above("PV_Voltage_Step_Abs", "Q3")
    )
    &
    (pv04_evidence >= 2)
)


# PV-05: Possible PV thermal abnormality

pv05 = (
    (df["High_PV_Temperature"] == 1)
    &
    above("Temperature_Difference", "Q3")
)


# Priority-based PV diagnosis

df["pv_fault"] = np.select(
    [
        pv01,
        pv03,
        pv04,
        pv05,
        pv02
    ],
    [
        2.1,
        2.3,
        2.3,
        2.4,
        2.2
    ],
    default=2.0
)


# ============================================================
# STEP 17: SHADING CLASSIFICATION
# ============================================================

# SHD-02: Possible uniform irradiance reduction

shd02_evidence = count_evidence(
    below("Direct_Sunlight_Component", "Q1"),
    below("Ia", "Q1"),
    below("P_DC", "Q1"),
    below("Pg", "Q1"),
    below("DC_Power_per_Irradiance", "Q1")
)

shd02 = (
    (df["GTI"] > MIN_GTI)
    &
    below("GTI", "Q1")
    &
    (shd02_evidence >= 3)
)


# SHD-03: Possible partial shading pattern

shd03_evidence = count_evidence(
    below("Ia", "Q1"),
    below("DC_Power_per_Irradiance", "Q1"),
    above("PV_Current_Step_Abs", "Q3"),
    above("PV_Voltage_Step_Abs", "Q3"),
    above("DC_Current_Variation", "Q3"),
    above("Trailing_AC_Variability", "Q3"),
    below("Conversion_Ratio", "Q1")
)

shd03 = (
    above("GTI", "Median")
    &
    (
        below("P_DC", "Q1")
        |
        below("DC_Power_per_Irradiance", "Q1")
    )
    &
    (shd03_evidence >= 2)
)

df["shading_fault"] = np.select(
    [shd02, shd03],
    [3.1, 3.2],
    default=3.0
)


# ============================================================
# STEP 18: FAULT DESCRIPTIONS
# ============================================================

inverter_descriptions = {
    1.0: "No inverter abnormality detected by rules",
    1.1: "Possible low AC power output",
    1.2: "Possible low conversion performance",
    1.3: "Possible DC-AC power mismatch",
    1.4: "Possible unstable AC output"
}

pv_descriptions = {
    2.0: "No PV abnormality detected by rules",
    2.1: "Possible low PV output",
    2.2: "Possible PV voltage abnormality",
    2.3: "Possible PV electrical instability",
    2.4: "Possible PV thermal abnormality"
}

shading_descriptions = {
    3.0: "No shading pattern detected by rules",
    3.1: "Possible uniform irradiance reduction",
    3.2: "Possible partial shading pattern"
}

df["inverter_fault_description"] = (
    df["inverter_fault"].map(inverter_descriptions)
)

df["pv_fault_description"] = (
    df["pv_fault"].map(pv_descriptions)
)

df["shading_fault_description"] = (
    df["shading_fault"].map(shading_descriptions)
)


# ============================================================
# STEP 19: REMOVE TEMPORARY COLUMN
# ============================================================

df.drop(
    columns=["_segment_id"],
    inplace=True
)


# ============================================================
# STEP 20: SAVE FINAL DATASET
# ============================================================

df.to_csv(
    output_file,
    index=False
)

print("\nFeature engineering completed successfully!")

print("Final dataset shape:", df.shape)

print("Output saved to:", output_file)


# ============================================================
# STEP 21: DISPLAY FAULT DISTRIBUTIONS
# ============================================================

print("\nINVERTER FAULT DISTRIBUTION")

print(
    df["inverter_fault"]
    .value_counts()
    .sort_index()
)

print("\nPV FAULT DISTRIBUTION")

print(
    df["pv_fault"]
    .value_counts()
    .sort_index()
)

print("\nSHADING FAULT DISTRIBUTION")

print(
    df["shading_fault"]
    .value_counts()
    .sort_index()
)


# ============================================================
# STEP 22: TEMPERATURE ANALYSIS
# ============================================================

print("\nPV TEMPERATURE ANALYSIS")

print(
    df[
        [
            "TPV",
            "TA",
            "Temperature_Difference",
            "Temperature_per_Irradiance"
        ]
    ].describe()
)

print(
    "\nRecords exceeding the illustrative PV temperature "
    f"monitoring threshold ({PV_MAX_TEMPERATURE} °C):"
)

print(
    (df["High_PV_Temperature"] == 1).sum()
)


# ============================================================
# STEP 23: COMPARE SHADING RULES WITH ORIGINAL LABELS
# ============================================================

print("\nORIGINAL FAULT LABEL DISTRIBUTION")

print(
    df["Fault"]
    .value_counts(dropna=False)
    .sort_index()
)

print("\nRULE-BASED SHADING VS ORIGINAL FAULT LABEL")

print(
    pd.crosstab(
        df["Fault"],
        df["shading_fault"],
        margins=True
    )
)


# ============================================================
# STEP 24: DISPLAY FINAL DATASET
# ============================================================

print("\nFIRST FIVE RECORDS")

print(df.head())

print("\nFINAL COLUMN NAMES")

print(df.columns.tolist())

print("\nALL OPERATIONS COMPLETED!")
