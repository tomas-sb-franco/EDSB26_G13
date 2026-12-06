# Type of data columns

NOMINAL_COLUMNS = [
    "City",
    "ZIP Code",
    "Offer",
    "Internet Type",
    "Contract",
    "Payment Method",
    "Zip Code Region",  # Feature engineered from ZIP Code column
]

ORDINAL_COLUMNS = [
    "Age Category",  # Feature engineered from Age column
    "Referral Category",  # Feature engineered from Number of Referrals column
    "Population Category",  # Feature engineered from Population column
    "Tenure Category",  # Feature engineered from Tenure in Months column
    "Months Until Expiry Category",  # Feature engineered from Months Until Expiry column
]

BINARY_COLUMNS = [
    "Married",
    "Dependents",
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
    "Female",
]

CONTINUOUS_COLUMNS = [
    "Avg Monthly Long Distance Charges",
    "Monthly Charge",
    "Total Charges",
    "Total Refunds",
    "Total Long Distance Charges",
    "Total Revenue",
]

INTEGER_COLUMNS = [
    "Age",
    "Number of Referrals",
    "Tenure in Months",
    "Avg Monthly GB Download",
    "Total Extra Data Charges",
    "CLTV",
    "Population",
    "Core Services Score",  # Feature engineered from the number of core services a customer has (Phone Service and Internet Service)
    "Add-on Services Score",  # Feature engineered from the number of add-on services a customer has (Online Security, Online Backup, etc)
    "Revenue per Tenure",  # Feature engineered from Total Revenue and Tenure in Months columns
    "Months Until Expiry",  # Feature engineered from Contract and Tenure in Months columns
]
