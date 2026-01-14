# Aortic Valve Disease Progression Predictor

A machine learning project that simulates and predicts the progression of Aortic Stenosis, with a specific focus on **Bicuspid Aortic Valve (BAV)** physiology in young adults.

## 🎯 Project Goal
Standard cardiovascular datasets often bias towards elderly, calcific stenosis. As a patient with Bicuspid Aortic Valve, I wanted to build a model that accurately represents the **congenital** versus **calcific** progression pathways. 

This project generates a synthetic patient cohort (inclusive of young adults) and trains three separate ML models to predict disease severity, optimal surgery type, and timeline to intervention.

## 🛠️ Tech Stack
* **Python:** Core logic and data generation.
* **Pandas/NumPy:** Data manipulation and synthetic simulation.
* **XGBoost:** Gradient Boosted Trees for severity classification.
* **TensorFlow/Keras:** Neural Networks for multi-class surgery recommendation.
* **Scikit-Learn:** Linear Regression for timeline prediction.

## 📂 Project Structure
* `generate_data.py`: Creates a 1,000-patient dataset. Features include **Bicuspid vs. Calcific etiology**, Age, BMI, and Aortic Valve Area (AVA). Implements medical logic (e.g., BAV progression rate ~0.12 cm²/yr vs 0.10 cm²/yr).
* `model_severity.py`: **XGBoost Classifier**. Predicts Mild/Moderate/Severe stenosis based on hemodynamic markers. Accuracy: >95%.
* `model_surgery.py`: **Neural Network**. Recommends intervention type (Mechanical, Bioprosthetic, TAVR, or Ross Procedure) based on age and lifestyle factors.
* `model_progression.py`: **Linear Regression**. Predicts precise "Years Until Surgery" based on current valve degradation rates.

## 🚀 How to Run
1.  **Install Dependencies:**
    ```bash
    pip install pandas numpy scikit-learn xgboost tensorflow matplotlib
    ```
    *(Mac Users: If XGBoost fails, run `brew install libomp`)*

2.  **Generate Data:**
    ```bash
    python generate_data.py
    ```
    *Creates `aortic_valve_data.csv` with 1,000 synthetic patients.*

3.  **Run Models:**
    ```bash
    python model_severity.py    # Classifies severity
    python model_surgery.py     # Recommends surgery type
    python model_progression.py # Predicts years to surgery
    ```

## 📊 Key Findings
* **Data Bias Correction:** Early iterations showed bias against the **Ross Procedure** for young adults. Adjusting the synthetic generator's probability distributions allowed the Neural Network to correctly recommend the Ross Procedure for patients <50 years old.
* **Feature Importance:** XGBoost confirmed that `AVA_cm2` (Valve Area) is the primary determinant of severity, validating the model's hemodynamic accuracy over simple age-based guessing.
* **Timeline Accuracy:** The regression model achieved a Mean Absolute Error (MAE) of **< 1.0 years**, providing highly reliable timeline estimates for surgical intervention.

## 🔮 Future Improvements
* Incorporate **Aortic Root Diameter** to better model aneurysm risks in Bicuspid patients.
* Add **4D Flow MRI** data parameters (Wall Shear Stress) for more precise turbulence modeling.
