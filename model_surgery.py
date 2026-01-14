import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

df = pd.read_csv('aortic_valve_data.csv')

# For Neural Nets data is handled differently than XGBoost
# Convert Etiology to numbers manually
le_etiology = LabelEncoder()
df['Etiology'] = le_etiology.fit_transform(df['Etiology'])

# Define Inputs (X) and Output (y)
X = df[['Age', 'BMI', 'Etiology', 'LVEF_percent', 'Mean_Gradient_mmHg']]
y = df['Surgery_Recommendation']

# Convert the surgery types (Ross, TAVR, etc.) into numbers (0, 1, 2, 3)
le_target = LabelEncoder()
y_encoded = le_target.fit_transform(y)
num_categories = len(le_target.classes_) 

# Scaling: To make sure when one number is 80 (Age) and another is 0.5 (Scale) to smoothe them all to be roughly -1 to 1.
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split Train/Test
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.2, random_state=42)

# --- NEURAL NETWORK ---
model = Sequential([
    # Layer 1: 16 neurons, 'relu' makes negative numbers become 0
    Dense(16, activation='relu', input_shape=(X_train.shape[1],)), 
    # Layer 2: 12 neurons, deeper patterns
    Dense(12, activation='relu'),
    # Output Layer: 'softmax' turns numbers into probabilities %
    Dense(num_categories, activation='softmax') 
])

# Compile model
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# --- TRAIN ---
print("Training Neural Network...")
# Epochs = how many times it reads the whole dataset. 
model.fit(X_train, y_train, epochs=30, batch_size=10, verbose=0)

# --- TEST ---
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Neural Network Accuracy: {accuracy * 100:.2f}%")

# --- EXAMPLE PREDICTION ---
# Tested on patient similar to me (Young, Bicuspid)
# Age 20, BMI 25, Etiology=0 (Bicuspid), LVEF 60, Gradient 15
young_patient = np.array([[20, 25, 0, 60, 15]]) 

young_scaled = scaler.transform(young_patient)

# Prediction
prediction = model.predict(young_scaled)
# Conversion(e.g., 2 -> 'Ross_Procedure')
predicted_class = le_target.inverse_transform([np.argmax(prediction)])

print(f"Surgery Recommendation for 20yr old Bicuspid patient: {predicted_class[0]}")