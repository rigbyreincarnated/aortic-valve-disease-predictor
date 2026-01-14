import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import xgboost as xgb

# Load the csv file
df = pd.read_csv('aortic_valve_data.csv')

le_sex = LabelEncoder()
df['Sex'] = le_sex.fit_transform(df['Sex']) # Male/Female becomes 0/1

le_etiology = LabelEncoder()
df['Etiology'] = le_etiology.fit_transform(df['Etiology']) # Bicuspid/Calcific becomes 0/1

le_severity = LabelEncoder()
df['Severity'] = le_severity.fit_transform(df['Severity']) # Mild/Mod/Sev becomes 0/1/2

# Pick the columns we want to use to predict (Features)
# Added 'Etiology' for Bicuspid patients
X = df[['Age', 'Sex', 'Etiology', 'BMI', 'AVA_cm2', 'Mean_Gradient_mmHg', 'LVEF_percent']]
y = df['Severity'] 

# Split data: 80% for studying (Train), 20% for the exam (Test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- BUILD MODEL ---
# Using XGBoost for tabular data (excel sheets)
model = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss')
model.fit(X_train, y_train) # Models learn from the data

# --- EVALUATE ---
# Ask the model to predict the answers for the Test set
y_pred = model.predict(X_test)

# Calculate score
accuracy = accuracy_score(y_test, y_pred)
print(f"XGBoost Severity Accuracy: {accuracy * 100:.2f}%")

# Show detailed report (Precision/Recall) to know where it fails
print(classification_report(y_test, y_pred, target_names=le_severity.classes_))

# --- 5. VISUALIZE ---
# Plot a graph showing which medical factors mattered most
xgb.plot_importance(model)
plt.title("Feature Importance (Includes Etiology)")
plt.show()