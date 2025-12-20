import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr
from sklearn.preprocessing import LabelEncoder, StandardScaler
import json
import os
import warnings

warnings.filterwarnings('ignore')

# Create output directories
os.makedirs('out/plots', exist_ok=True)

print("=" * 80)
print("PART 2: EXPLORATORY DATA ANALYSIS")
print("=" * 80)

# ==================== LOAD & PREPARE DATA ====================
print("\n📥 Loading diabetes dataset...")
diabetes_df = pd.read_csv('diabetes_prediction_dataset.csv')
print(f"✓ Dataset loaded: {diabetes_df.shape[0]} rows")

# Data cleaning (apply same logic as ETL)
quarantine_mask = (
    (diabetes_df['blood_glucose_level'] < 80) |
    (diabetes_df['age'] < 1) |
    (diabetes_df['bmi'] < 10)
)
diabetes_df_clean = diabetes_df[~quarantine_mask].copy()
print(f"✓ Cleaned dataset: {len(diabetes_df_clean)} rows")

# ==================== 1. SUMMARY STATISTICS ====================
print("\n1️⃣  SUMMARY STATISTICS")
print("-" * 80)

# Numeric columns for summary
numeric_columns = ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level']
summary_stats = diabetes_df_clean[numeric_columns].describe().T

# Calculate missing percentage
missing_pct = (diabetes_df_clean[numeric_columns].isnull().sum() / len(diabetes_df_clean) * 100).round(2)

summary_table = pd.DataFrame({
    'Feature': numeric_columns,
    'Mean': summary_stats['mean'].round(2),
    'Std': summary_stats['std'].round(2),
    'Min': summary_stats['min'].round(2),
    'Median': summary_stats['50%'].round(2),
    'Max': summary_stats['max'].round(2),
    '% Missing': [missing_pct.get(col, 0) for col in numeric_columns]
})

print("\nNumeric Features Summary:")
print(summary_table.to_string(index=False))

# Gender distribution
gender_counts = diabetes_df_clean['gender'].value_counts()
print(f"\n\nGender Distribution:")
for gender, count in gender_counts.items():
    print(f"  {gender}: {count}")

# Smoking history counts
smoking_counts = diabetes_df_clean['smoking_history'].value_counts()
print(f"\nSmoking History Counts:")
for status, count in smoking_counts.items():
    print(f"  {status}: {count}")

# Diabetes prevalence
diabetes_counts = diabetes_df_clean['diabetes'].value_counts()
diabetes_pct = diabetes_df_clean['diabetes'].value_counts(normalize=True) * 100

print(f"\nDiabetes Prevalence:")
print(f"  No (0): {diabetes_counts[0]} records ({diabetes_pct[0]:.2f}%)")
print(f"  Yes (1): {diabetes_counts[1]} records ({diabetes_pct[1]:.2f}%)")

# ==================== 2. CORRELATION & FEATURE INSIGHTS ====================
print("\n\n2️⃣  CORRELATION & FEATURE INSIGHTS")
print("-" * 80)

# Prepare data for correlation
df_for_corr = diabetes_df_clean.copy()

# Encode categorical variables for correlation
le_gender = LabelEncoder()
df_for_corr['gender_encoded'] = le_gender.fit_transform(df_for_corr['gender'])

le_smoking = LabelEncoder()
df_for_corr['smoking_history_encoded'] = le_smoking.fit_transform(df_for_corr['smoking_history'])

# Select numeric and encoded features
numeric_features = ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level', 
                   'hypertension', 'heart_disease', 'gender_encoded', 'smoking_history_encoded']

# Compute Pearson correlations with diabetes
correlations = {}
for feature in numeric_features:
    corr, pval = pearsonr(df_for_corr[feature], df_for_corr['diabetes'])
    correlations[feature] = corr

# Sort by absolute correlation
sorted_corr = sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True)

print("\nPearson Correlations with Diabetes (highest → lowest):")
print(f"{'Feature':<35} {'Correlation':>12}")
print("-" * 50)
for feature, corr in sorted_corr:
    display_name = feature.replace('_encoded', '')
    print(f"{display_name:<35} {corr:>12.4f}")

# Save correlations to JSON
correlation_json = {
    'correlations': [
        {'feature': feature.replace('_encoded', ''), 'correlation': float(corr)}
        for feature, corr in sorted_corr
    ]
}

with open('correlation.json', 'w', encoding='utf-8') as f:

    json.dump(correlation_json, f, indent=2)

print("\n✅ Saved to: correlation.json")

# ==================== 3. RISK GROUP STATISTICS ====================
print("\n\n3️⃣  RISK GROUP STATISTICS")
print("-" * 80)

risk_groups_data = []

# Elderly (age >= 60)
elderly = diabetes_df_clean[diabetes_df_clean['age'] >= 60]
elderly_diabetes_pct = (elderly['diabetes'].sum() / len(elderly) * 100) if len(elderly) > 0 else 0
risk_groups_data.append({
    'Cohort': 'Elderly',
    'Condition': 'age >= 60',
    'N': len(elderly),
    'Diabetes %': round(elderly_diabetes_pct, 2)
})

# Overweight (BMI >= 30)
overweight = diabetes_df_clean[diabetes_df_clean['bmi'] >= 30]
overweight_diabetes_pct = (overweight['diabetes'].sum() / len(overweight) * 100) if len(overweight) > 0 else 0
risk_groups_data.append({
    'Cohort': 'Overweight',
    'Condition': 'bmi >= 30',
    'N': len(overweight),
    'Diabetes %': round(overweight_diabetes_pct, 2)
})

# Hypertension (hypertension = 1)
hypertension = diabetes_df_clean[diabetes_df_clean['hypertension'] == 1]
hypertension_diabetes_pct = (hypertension['diabetes'].sum() / len(hypertension) * 100) if len(hypertension) > 0 else 0
risk_groups_data.append({
    'Cohort': 'Hypertension',
    'Condition': 'hypertension = 1',
    'N': len(hypertension),
    'Diabetes %': round(hypertension_diabetes_pct, 2)
})

# Heart Disease (heart_disease = 1)
heart_disease = diabetes_df_clean[diabetes_df_clean['heart_disease'] == 1]
heart_disease_diabetes_pct = (heart_disease['diabetes'].sum() / len(heart_disease) * 100) if len(heart_disease) > 0 else 0
risk_groups_data.append({
    'Cohort': 'Heart Disease',
    'Condition': 'heart_disease = 1',
    'N': len(heart_disease),
    'Diabetes %': round(heart_disease_diabetes_pct, 2)
})

# High Glucose (blood_glucose_level >= 180)
high_glucose = diabetes_df_clean[diabetes_df_clean['blood_glucose_level'] >= 180]
high_glucose_diabetes_pct = (high_glucose['diabetes'].sum() / len(high_glucose) * 100) if len(high_glucose) > 0 else 0
risk_groups_data.append({
    'Cohort': 'High Glucose',
    'Condition': 'blood_glucose_level >= 180',
    'N': len(high_glucose),
    'Diabetes %': round(high_glucose_diabetes_pct, 2)
})

# Smokers (smoking_history in {current, ever, former})
smokers = diabetes_df_clean[diabetes_df_clean['smoking_history'].isin(['current', 'ever', 'former'])]
smokers_diabetes_pct = (smokers['diabetes'].sum() / len(smokers) * 100) if len(smokers) > 0 else 0
risk_groups_data.append({
    'Cohort': 'Smokers',
    'Condition': 'smoking_history ∈ {current, ever, former}',
    'N': len(smokers),
    'Diabetes %': round(smokers_diabetes_pct, 2)
})

risk_groups_df = pd.DataFrame(risk_groups_data)
print("\nRisk Group Analysis:")
print(risk_groups_df.to_string(index=False))

# Save to CSV
risk_groups_df.to_csv('risk_groups.csv', index=False)
print("\n✅ Saved to: risk_groups.csv")

# ==================== 4. FEATURE DISTRIBUTIONS ====================
print("\n\n4️⃣  FEATURE DISTRIBUTIONS")
print("-" * 80)

# 4A. Histograms
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Feature Distributions: age, BMI, HbA1c Level, Blood Glucose Level',
             fontsize=14, fontweight='bold')

hist_features = ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level']
colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']

for idx, (ax, feature, color) in enumerate(zip(axes.flat, hist_features, colors)):
    ax.hist(diabetes_df_clean[feature], bins=30, color=color, alpha=0.7, edgecolor='black', linewidth=1.2)
    ax.set_xlabel(feature, fontsize=11, fontweight='bold')
    ax.set_ylabel('Frequency', fontsize=11, fontweight='bold')
    ax.set_title(f'Distribution of {feature}', fontsize=12, fontweight='bold')
    ax.grid(alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig('out/plots/feature_distributions_histogram.png', dpi=300, bbox_inches='tight')
print("✅ Saved: out/plots/feature_distributions_histogram.png")
plt.close()

# 4B. Boxplots by diabetes status
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Feature Distributions by Diabetes Status (Boxplots)',
             fontsize=14, fontweight='bold')

box_features = ['age', 'bmi', 'blood_glucose_level', 'HbA1c_level']

for idx, (ax, feature) in enumerate(zip(axes.flat, box_features)):
    data_by_diabetes = [
        diabetes_df_clean[diabetes_df_clean['diabetes'] == 0][feature],
        diabetes_df_clean[diabetes_df_clean['diabetes'] == 1][feature]
    ]
    bp = ax.boxplot(data_by_diabetes, labels=['No Diabetes', 'Diabetes'], patch_artist=True)
    
    # Color the boxes
    colors_box = ['#90EE90', '#FF6B6B']
    for patch, color in zip(bp['boxes'], colors_box):
        patch.set_facecolor(color)
    
    ax.set_ylabel(feature, fontsize=11, fontweight='bold')
    ax.set_title(f'{feature} by Diabetes Status', fontsize=12, fontweight='bold')
    ax.grid(alpha=0.3, linestyle='--', axis='y')

plt.tight_layout()
plt.savefig('out/plots/feature_distributions_boxplot.png', dpi=300, bbox_inches='tight')
print("✅ Saved: out/plots/feature_distributions_boxplot.png")
plt.close()

# 4C. Bar chart: Smoking history vs diabetes prevalence
fig, ax = plt.subplots(figsize=(12, 6))

smoking_diabetes = diabetes_df_clean.groupby('smoking_history')['diabetes'].agg(['sum', 'count'])
smoking_diabetes['prevalence'] = (smoking_diabetes['sum'] / smoking_diabetes['count'] * 100).round(2)

bars = ax.bar(range(len(smoking_diabetes)), smoking_diabetes['prevalence'], 
              color=['#3498db', '#e74c3c', '#f39c12', '#2ecc71', '#9b59b6', '#1abc9c'], 
              alpha=0.8, edgecolor='black', linewidth=1.5)

ax.set_xlabel('Smoking History', fontsize=12, fontweight='bold')
ax.set_ylabel('Diabetes Prevalence (%)', fontsize=12, fontweight='bold')
ax.set_title('Diabetes Prevalence by Smoking History', fontsize=14, fontweight='bold')
ax.set_xticks(range(len(smoking_diabetes)))
ax.set_xticklabels(smoking_diabetes.index, fontsize=10, rotation=45, ha='right')
ax.grid(alpha=0.3, axis='y', linestyle='--')

# Add value labels on bars
for idx, (bar, val) in enumerate(zip(bars, smoking_diabetes['prevalence'])):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
            f'{val:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig('out/plots/diabetes_by_smoking_history.png', dpi=300, bbox_inches='tight')
print("✅ Saved: out/plots/diabetes_by_smoking_history.png")
plt.close()

# ==================== 5. MULTICOLLINEARITY CHECK ====================
print("\n\n5️⃣  MULTICOLLINEARITY CHECK")
print("-" * 80)

# Compute correlation matrix with encoded features
numeric_for_corr = ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level', 
                    'hypertension', 'heart_disease', 'gender_encoded', 'smoking_history_encoded']
corr_matrix = df_for_corr[numeric_for_corr].corr()

# Find high correlations (absolute value > 0.8)
high_corr_pairs = []
for i in range(len(corr_matrix.columns)):
    for j in range(i+1, len(corr_matrix.columns)):
        corr_val = corr_matrix.iloc[i, j]
        if abs(corr_val) > 0.8:
            high_corr_pairs.append({
                'Feature 1': corr_matrix.columns[i].replace('_encoded', ''),
                'Feature 2': corr_matrix.columns[j].replace('_encoded', ''),
                'Correlation': round(corr_val, 4)
            })

# Create multicollinearity report
with open('multicollinearity.txt', 'w', encoding='utf-8') as f:
    f.write("MULTICOLLINEARITY CHECK REPORT\n")
    f.write("=" * 70 + "\n\n")
    f.write(f"Dataset: Diabetes Prediction Dataset\n")
    f.write(f"Records analyzed: {len(df_for_corr)}\n")
    f.write(f"Threshold: Absolute correlation > 0.8\n")
    f.write(f"Total features analyzed: {len(numeric_for_corr)}\n\n")
    
    if high_corr_pairs:
        f.write("HIGH CORRELATIONS DETECTED:\n")
        f.write("-" * 70 + "\n")
        for pair in high_corr_pairs:
            f.write(f"⚠️  {pair['Feature 1']} <-> {pair['Feature 2']}: r={pair['Correlation']}\n")
    else:
        f.write(" NO HIGH CORRELATIONS DETECTED\n")
        f.write("All feature pairs have |correlation| <= 0.8\n")
        f.write("Dataset is suitable for modeling without multicollinearity concerns.\n")

if high_corr_pairs:
    print("\n⚠️  High Correlation Detected:")
    for pair in high_corr_pairs:
        print(f"  {pair['Feature 1']} <-> {pair['Feature 2']}: r={pair['Correlation']}")
else:
    print("\n✅ No high correlations (>0.8) detected - Dataset is safe for modeling")

print("✅ Saved to: multicollinearity.txt")

# Save correlation heatmap
fig, ax = plt.subplots(figsize=(12, 10))
display_cols = [col.replace('_encoded', '') for col in numeric_for_corr]
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0,
            square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax,
            vmin=-1, vmax=1, xticklabels=display_cols, yticklabels=display_cols)
ax.set_title('Correlation Matrix - Multicollinearity Check', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('out/plots/correlation_heatmap.png', dpi=300, bbox_inches='tight')
print("✅ Saved: out/plots/correlation_heatmap.png")
plt.close()

print("\n" + "=" * 80)
print("✅ PART 2 COMPLETE - All EDA deliverables created")
print("=" * 80)

print("\n📊 OUTPUT FILES CREATED:")
print("   ✓ correlation.json")
print("   ✓ risk_groups.csv")
print("   ✓ multicollinearity.txt")
print("   ✓ out/plots/feature_distributions_histogram.png")
print("   ✓ out/plots/feature_distributions_boxplot.png")
print("   ✓ out/plots/diabetes_by_smoking_history.png")
print("   ✓ out/plots/correlation_heatmap.png")