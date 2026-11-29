# Define baseline parameters (used by transformer and outlier detection functions)
CARDINALITY_THRESHOLD = 25  # Exclude low-cardinality numerical features
ZERO_RATIO_THRESHOLD = 0.90  # Exclude zero-inflated features

# Define data transformer parameters for fitting function
SKEW_THRESHOLD = 0.75  # Applied to features with moderately high to severe skewness

# Define parameters for encoding
MAX_CARDINALITY = 10  # Maximum cardinality
MIN_FREQUENCY = 0.03  # Minimum frequency

# Define parameters for scaling
SCALER_TYPE = "standard"  # Scaler type: "standard", "minmax" or "robust".

# Define parameters for outlier detection
IQR_FACTOR = 1.5  # Interquartile range factor for outlier detection
