import pandas as pd
from ydata_profiling import ProfileReport
from pathlib import Path

# --- PHASE 1: DATA CONFIGURATION ---

# 1- Load the CSV files into DataFrames

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent

raw_data_path = REPO_ROOT / "data" / "raw"
merged_data_path = REPO_ROOT / "data" / "merged"
reports_path = REPO_ROOT / "reports"

file_path = "./Telco_customer_churn/"  # Path to the CSV files
df_demo = pd.read_csv(
    raw_data_path / "Telco_customer_churn_demographics.csv", delimiter=";"
)
df_loc = pd.read_csv(raw_data_path / "Telco_customer_churn_location.csv", delimiter=";")
df_pop = pd.read_csv(
    raw_data_path / "Telco_customer_churn_population.csv", delimiter=";"
)
df_serv = pd.read_csv(
    raw_data_path / "Telco_customer_churn_services.csv",
    delimiter=";",
    keep_default_na=False,
)
df_stat = pd.read_csv(raw_data_path / "Telco_customer_churn_status.csv", delimiter=";")

# 2- Remove 'Count' columns
for df in [df_demo, df_loc, df_serv, df_stat]:
    if "Count" in df.columns:
        df.drop(columns=["Count"], inplace=True)
    if "Count.1" in df.columns:
        df.drop(columns=["Count.1"], inplace=True)

# print(df_demo.head())
# print(df_loc.head())
# print(df_pop.head())
# print(df_serv.head())
# print(df_stat.head())

# 3- Merge the DataFrames
# 3a- On 'Customer ID'
df_merged = df_demo.merge(df_loc, on="Customer ID", how="left")
df_merged = df_merged.merge(df_serv, on="Customer ID", how="left")
df_merged = df_merged.merge(df_stat, on="Customer ID", how="left")

# 3b- On 'ZIP Code'
df_merged = df_merged.merge(df_pop, on="Zip Code", how="left")

# 4 - Filter 'Customer Status' by 'Churned' and 'Stayed'
df_merged = df_merged[df_merged["Customer Status"].isin(["Churned", "Stayed"])]


# --- PHASE 2: EXPLORATORY DATA ANALYSIS (EDA) ---

# 1- Drop 'Country', 'State', 'Quarter_x' and 'Quarter_y' columns because they are constant and not useful for analysis
df_merged.drop(columns=["Country", "State", "Quarter_x", "Quarter_y"], inplace=True)

# 2- Transform text columns to float or integer types where applicable
float_columns = [
    "Avg Monthly Long Distance Charges",
    "Monthly Charge",
    "Total Charges",
    "Total Refunds",
    "Total Long Distance Charges",
    "Total Revenue",
]

for col in float_columns:
    df_merged[col] = (
        df_merged[col].astype(str).str.replace(",", ".")
    )  # Replace comma with dot for decimal conversion

    df_merged[col] = pd.to_numeric(df_merged[col])  # Float conversion

# 3- Binary conversions

# 3a- Target conversion: Convert 'Customer Status' to binary values (1 for 'Churned', 0 for 'Stayed')
df_merged["Customer Status"] = df_merged["Customer Status"].map(
    {"Churned": 1, "Stayed": 0}
)

# 3b- Binary conversion: Convert 'Yes'/'No' columns to binary values (1 for 'Yes', 0 for 'No')
yes_no_columns = [
    "Under 30",
    "Senior Citizen",
    "Married",
    "Dependents",
    "Referred a Friend",
    "Phone Service",
    "Multiple Lines",
    "Internet Service",
    "Online Security",
    "Online Backup",
    "Device Protection Plan",
    "Premium Tech Support",
    "Streaming TV",
    "Streaming Movies",
    "Streaming Music",
    "Unlimited Data",
    "Paperless Billing",
    "Churn Label",
]

for col in yes_no_columns:
    df_merged[col] = df_merged[col].map({"Yes": 1, "No": 0})

# 3c- Binary conversion: Convert 'Gender' column to binary values (1 for 'Female', 0 for 'Male')
df_merged["Gender"] = df_merged["Gender"].map({"Female": 1, "Male": 0})


# 4- Generate a profiling report (exploratory data analysis) using ydata-profiling
profile = ProfileReport(
    df_merged, title="Telco Customer Churn Profiling Report", explorative=True
)

# 5- Save the profiling report as an HTML file
profile.to_file(reports_path / "Telco_customer_churn_profiling_report.html")


df_merged.info()
# print(df_merged.head())
df_merged.to_csv(
    merged_data_path / "Telco_customer_churn_merged.csv", index=False, sep=";"
)
