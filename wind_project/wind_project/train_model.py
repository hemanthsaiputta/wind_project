"""
Wind Category Prediction - Model Training & Preprocessing
Classification Problem: Predict Wind Category based on weather conditions
"""

# ─── 1. Import Libraries ──────────────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)

# ─── 2. Import Dataset ────────────────────────────────────────────────────────
print("=" * 60)
print("WIND CATEGORY PREDICTION - CLASSIFICATION PROBLEM")
print("=" * 60)

df = pd.read_csv('wind_data.csv')
print("\n[INFO] Dataset loaded successfully!")
print(f"Shape: {df.shape}")
print("\nFirst 5 rows:")
print(df.head())
print("\nDataset Info:")
print(df.info())
print("\nStatistical Summary:")
print(df.describe())

# ─── 3. Check for Null Values ─────────────────────────────────────────────────
print("\n[INFO] Checking for Null Values...")
print(df.isnull().sum())

# ─── 4. Data Visualization ────────────────────────────────────────────────────
print("\n[INFO] Generating Data Visualizations...")

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('Wind Data - Exploratory Data Analysis', fontsize=16, fontweight='bold')

# Distribution of target variable
wind_counts = df['Wind_Category'].value_counts()
axes[0, 0].bar(wind_counts.index, wind_counts.values, color=['#3498db','#2ecc71','#e74c3c','#f39c12'])
axes[0, 0].set_title('Wind Category Distribution')
axes[0, 0].set_xlabel('Wind Category')
axes[0, 0].set_ylabel('Count')
axes[0, 0].tick_params(axis='x', rotation=15)

# Wind Speed distribution
axes[0, 1].hist(df['Wind_Speed'], bins=10, color='#3498db', edgecolor='black', alpha=0.7)
axes[0, 1].set_title('Wind Speed Distribution')
axes[0, 1].set_xlabel('Wind Speed (km/h)')
axes[0, 1].set_ylabel('Frequency')

# Temperature vs Wind Speed scatter
scatter_colors = {'Calm': '#2ecc71', 'Light': '#3498db', 'Moderate': '#f39c12',
                  'Strong': '#e67e22', 'Very Strong': '#e74c3c'}
for cat, color in scatter_colors.items():
    mask = df['Wind_Category'] == cat
    if mask.any():
        axes[0, 2].scatter(df[mask]['Temperature'], df[mask]['Wind_Speed'],
                           label=cat, color=color, alpha=0.8, s=60)
axes[0, 2].set_title('Temperature vs Wind Speed')
axes[0, 2].set_xlabel('Temperature (°C)')
axes[0, 2].set_ylabel('Wind Speed (km/h)')
axes[0, 2].legend(fontsize=7)

# Correlation heatmap
numeric_cols = df.select_dtypes(include=[np.number]).columns
corr_matrix = df[numeric_cols].corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f',
            ax=axes[1, 0], square=True)
axes[1, 0].set_title('Feature Correlation Heatmap')

# Weather Condition vs Wind Speed boxplot
weather_groups = df.groupby('Weather_Condition')['Wind_Speed'].apply(list)
axes[1, 1].boxplot(weather_groups.values, labels=weather_groups.index, patch_artist=True)
axes[1, 1].set_title('Weather Condition vs Wind Speed')
axes[1, 1].set_xlabel('Weather Condition')
axes[1, 1].set_ylabel('Wind Speed')
axes[1, 1].tick_params(axis='x', rotation=20)

# Humidity vs Wind Speed
axes[1, 2].scatter(df['Humidity'], df['Wind_Speed'], c='#9b59b6', alpha=0.7, s=60)
axes[1, 2].set_title('Humidity vs Wind Speed')
axes[1, 2].set_xlabel('Humidity (%)')
axes[1, 2].set_ylabel('Wind Speed (km/h)')

plt.tight_layout()
plt.savefig('Flask/static/eda_plots.png', dpi=150, bbox_inches='tight')
plt.close()
print("[INFO] EDA plots saved to Flask/static/eda_plots.png")

# ─── 5. Handle Missing Data ───────────────────────────────────────────────────
print("\n[INFO] Handling Missing Data...")
df.fillna(df.select_dtypes(include=[np.number]).mean(), inplace=True)
print("Numerical NaN values filled with column means.")

# ─── 6. Label Encoding ────────────────────────────────────────────────────────
print("\n[INFO] Applying Label Encoding...")
le_weather = LabelEncoder()
df['Weather_Condition_Enc'] = le_weather.fit_transform(df['Weather_Condition'])
print(f"Weather_Condition classes: {list(le_weather.classes_)}")

# Save the label encoder
with open('Flask/weather_encoder.sav', 'wb') as f:
    pickle.dump(le_weather, f)

# ─── 7. One Hot Encoding ──────────────────────────────────────────────────────
print("\n[INFO] Applying One Hot Encoding on Weather_Condition...")
df_encoded = pd.get_dummies(df, columns=['Weather_Condition'], prefix='WC', drop_first=False)
print(f"Shape after One Hot Encoding: {df_encoded.shape}")

# ─── 8. Encode Target ────────────────────────────────────────────────────────
le_target = LabelEncoder()
y_encoded = le_target.fit_transform(df['Wind_Category'])
target_classes = list(le_target.classes_)
print(f"\nTarget classes: {target_classes}")

with open('Flask/target_encoder.sav', 'wb') as f:
    pickle.dump(le_target, f)

# ─── 9. Feature Selection & Scaling ──────────────────────────────────────────
feature_cols = ['Temperature', 'Humidity', 'Pressure', 'Wind_Speed', 'Wind_Direction']
X = df[feature_cols].values
y = y_encoded

print(f"\n[INFO] Feature Scaling with StandardScaler...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("Features scaled successfully.")

with open('Flask/scaler.sav', 'wb') as f:
    pickle.dump(scaler, f)

# ─── 10. Train/Test Split ─────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=None)
print(f"\n[INFO] Data split: Train={X_train.shape[0]}, Test={X_test.shape[0]}")

# ─── 11. Model Building & Comparison ─────────────────────────────────────────
print("\n[INFO] Training Multiple Models...")

models = {
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42)
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"  {name}: Accuracy = {acc:.4f}")

# Best model
best_model_name = max(results, key=results.get)
best_model = models[best_model_name]
best_acc = results[best_model_name]
print(f"\n[INFO] Best Model: {best_model_name} (Accuracy: {best_acc:.4f})")

# ─── 12. Model Evaluation ─────────────────────────────────────────────────────
print("\n[INFO] Detailed Evaluation of Best Model...")
y_pred_best = best_model.predict(X_test)

present_classes = sorted(set(y_test) | set(y_pred_best))
present_names = [target_classes[i] for i in present_classes]
print("\nClassification Report:")
print(classification_report(y_test, y_pred_best,
                             labels=present_classes,
                             target_names=present_names,
                             zero_division=0))

# Confusion Matrix plot
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Model Evaluation', fontsize=14, fontweight='bold')

# Confusion matrix
cm = confusion_matrix(y_test, y_pred_best)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=present_names)
disp.plot(ax=axes[0], colorbar=False, cmap='Blues')
axes[0].set_title(f'Confusion Matrix\n({best_model_name})')
axes[0].tick_params(axis='x', rotation=20)

# Model comparison bar chart
bars = axes[1].bar(results.keys(), results.values(),
                   color=['#3498db','#2ecc71','#e74c3c','#9b59b6'])
axes[1].set_ylim(0, 1.1)
axes[1].set_title('Model Accuracy Comparison')
axes[1].set_ylabel('Accuracy')
axes[1].tick_params(axis='x', rotation=15)
for bar, val in zip(bars, results.values()):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                 f'{val:.2f}', ha='center', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig('Flask/static/model_evaluation.png', dpi=150, bbox_inches='tight')
plt.close()
print("[INFO] Model evaluation plot saved to Flask/static/model_evaluation.png")

# ─── 13. Save Best Model ──────────────────────────────────────────────────────
model_path = 'Flask/wind_model.sav'
with open(model_path, 'wb') as f:
    pickle.dump(best_model, f)
print(f"\n[INFO] Best model saved to {model_path}")
print("\n✅ Training complete! All files saved to Flask/ folder.")
print("=" * 60)
