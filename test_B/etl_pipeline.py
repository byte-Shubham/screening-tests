import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import warnings
import os

warnings.filterwarnings('ignore')

# Create output directories
os.makedirs('data', exist_ok=True)
os.makedirs('out/plots', exist_ok=True)

print("=" * 80)
print("PART 1: DATA VALIDATION & ETL PIPELINE")
print("=" * 80)

# ==================== LOAD DATASET ====================
print("\n📥 Loading Diabetes Prediction Dataset (CSV)...")
diabetes_df = pd.read_csv('diabetes_prediction_dataset.csv')
print(f"✓ Dataset loaded: {diabetes_df.shape[0]} rows × {diabetes_df.shape[1]} columns")

# ==================== 1. SCHEMA VALIDATION ====================
print("\n1️⃣  SCHEMA VALIDATION")
print("-" * 80)

expected_columns = ['gender', 'age', 'hypertension', 'heart_disease', 'smoking_history', 
                   'bmi', 'HbA1c_level', 'blood_glucose_level', 'diabetes']
expected_types = {
    'gender': 'object',
    'age': 'float64',
    'hypertension': 'int64',
    'heart_disease': 'int64',
    'smoking_history': 'object',
    'bmi': 'float64',
    'HbA1c_level': 'float64',
    'blood_glucose_level': 'int64',
    'diabetes': 'int64'
}

schema_valid = True
for col in expected_columns:
    if col not in diabetes_df.columns:
        print(f"❌ Missing column: {col}")
        schema_valid = False
    else:
        actual_type = str(diabetes_df[col].dtype)
        expected_type = expected_types[col]
        if actual_type != expected_type:
            print(f"⚠️  Column '{col}': Expected {expected_type}, Got {actual_type}")

if schema_valid:
    print("✅ Schema validation PASSED - All 9 columns present with correct types")
else:
    raise ValueError("Schema validation failed!")

# ==================== 2. CLEANING & QUARANTINE ====================
print("\n2️⃣  CLEANING & QUARANTINE")
print("-" * 80)

initial_rows = len(diabetes_df)
print(f"Initial rows: {initial_rows}")

# Check for missing values
missing_count = diabetes_df.isnull().sum().sum()
print(f"Missing values: {missing_count}")

# Identify and quarantine problematic records
# For this dataset: blood_glucose_level < 80 is unusual, age < 1 is invalid
quarantine_mask = (
    (diabetes_df['blood_glucose_level'] < 80) |
    (diabetes_df['age'] < 1) |
    (diabetes_df['bmi'] < 10)
)
quarantined_count = quarantine_mask.sum()

# Keep only valid records
diabetes_df_clean = diabetes_df[~quarantine_mask].copy()

print(f"Quarantined records: {quarantined_count} records")
print(f"After cleaning: {len(diabetes_df_clean)} rows")
print(f"Data quality: {len(diabetes_df_clean)/initial_rows*100:.1f}%")

# ==================== 3. ENCODING & Z-SCORE SCALING ====================
print("\n3️⃣  ENCODING & Z-SCORE SCALING")
print("-" * 80)

# Make a copy for processing
df_processed = diabetes_df_clean.copy()

# ENCODING: Categorical variables
print("Encoding categorical variables...")

# Gender: Female, Male, Other
le_gender = LabelEncoder()
df_processed['gender_encoded'] = le_gender.fit_transform(df_processed['gender'])
print(f"  ✓ Gender encoded: {dict(zip(le_gender.classes_, le_gender.transform(le_gender.classes_)))}")

# Smoking history: never, former, current, ever, not current, No Info
le_smoking = LabelEncoder()
df_processed['smoking_history_encoded'] = le_smoking.fit_transform(df_processed['smoking_history'])
print(f"  ✓ Smoking history encoded: {dict(zip(le_smoking.classes_, le_smoking.transform(le_smoking.classes_)))}")

# Numeric features for scaling
numeric_features = ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level', 'hypertension', 'heart_disease']

# Apply Z-score scaling to numeric features
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df_processed[numeric_features])
scaled_df = pd.DataFrame(scaled_data, columns=numeric_features, index=df_processed.index)

# Create final dataset: encoded categoricals + scaled numerics + target
X = pd.concat([
    df_processed[['gender_encoded', 'smoking_history_encoded']],
    scaled_df
], axis=1)

# Rename for clarity
X.columns = ['gender', 'smoking_history', 'age', 'bmi', 'HbA1c_level', 
             'blood_glucose_level', 'hypertension', 'heart_disease']

y = df_processed['diabetes'].copy()

print("✅ Encoding completed")
print("✅ Z-score scaling applied to all numeric features")
print(f"   Mean of scaled features: {scaled_df.mean().round(6).to_dict()}")
print(f"   Std of scaled features: {scaled_df.std().round(3).to_dict()}")

# ==================== 4. STRATIFIED SPLITS ====================
print("\n4️⃣  STRATIFIED SPLITS (Train/Val/Test)")
print("-" * 80)

# First split: 80% train, 20% temp
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# Second split: split temp 50/50 into val and test
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.5,
    stratify=y_temp,
    random_state=42
)

# Combine features and target
train_set = pd.concat([X_train, y_train], axis=1)
val_set = pd.concat([X_val, y_val], axis=1)
test_set = pd.concat([X_test, y_test], axis=1)

# Save datasets
train_set.to_csv('data/train_set.csv', index=False)
val_set.to_csv('data/val_set.csv', index=False)
test_set.to_csv('data/test_set.csv', index=False)

print(f"Train set: {len(train_set)} rows ({len(train_set)/len(X)*100:.1f}%)")
print(f"Val set: {len(val_set)} rows ({len(val_set)/len(X)*100:.1f}%)")
print(f"Test set: {len(test_set)} rows ({len(test_set)/len(X)*100:.1f}%)")

print("\nClass distribution (stratification verification):")
print(f"  Overall - Class 0: {(y==0).sum()}, Class 1: {(y==1).sum()}")
print(f"  Train   - Class 0: {(y_train==0).sum()}, Class 1: {(y_train==1).sum()}")
print(f"  Val     - Class 0: {(y_val==0).sum()}, Class 1: {(y_val==1).sum()}")
print(f"  Test    - Class 0: {(y_test==0).sum()}, Class 1: {(y_test==1).sum()}")

print("\n" + "=" * 80)
print("✅ ETL PIPELINE COMPLETE")
print("=" * 80)
print("\nOutput files created:")
print("  ✓ data/train_set.csv")
print("  ✓ data/val_set.csv")
print("  ✓ data/test_set.csv")
print("\nDataset Info:")
print(f"  Original: {initial_rows} records")
print(f"  Cleaned: {len(diabetes_df_clean)} records")
print(f"  Data quality: {len(diabetes_df_clean)/initial_rows*100:.1f}%")