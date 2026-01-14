import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt

df = pd.read_csv('aortic_valve_data.csv')

# --- PREPROCESSING ---
# Convert Etiology to numbers (0/1)
le_etiology = LabelEncoder()
df['Etiology'] = le_etiology.fit_transform(df['Etiology'])

# Features (Inputs) -> Target (Years)
X = df[['AVA_cm2', 'Mean_Gradient_mmHg', 'Age', 'Etiology']]
y = df['Years_Until_Surgery']

# Split Train/Test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- BUILD MODEL ---
# Linear Regression draws a "Line of Best Fit" through the data points
model = LinearRegression()
model.fit(X_train, y_train)

# --- EVALUATE ---
predictions = model.predict(X_test)

# Mean Absolute Error (MAE): On average, how many years is my guess off by?
mae = mean_absolute_error(y_test, predictions)
print(f"Average Prediction Error: +/- {mae:.2f} Years")

# --- PREDICTION FOR ME ---
# AVA 1.3, Gradient 20, Age 20, Etiology 0 (Bicuspid)
# Note: Assuming Bicuspid is 0. If code outputs 'Calcific' as 0, swap this.
my_data = [[1.3, 20, 20, 0]] 
pred_years = model.predict(my_data)
print(f"Predicted years until surgery for 20yr old Bicuspid patient (AVA 1.3): {pred_years[0]:.1f} years")

# --- VISUALIZATION ---
# Scatter plot to visually check if the predictions follow the real data
plt.scatter(y_test, predictions, alpha=0.5, color='purple')
plt.plot([0, 20], [0, 20], color='red', linestyle='--') # The "Perfect Prediction" line
plt.xlabel("Actual Years")
plt.ylabel("Predicted Years")
plt.title("Timeline Prediction (Inclusive of Bicuspid)")
plt.show()