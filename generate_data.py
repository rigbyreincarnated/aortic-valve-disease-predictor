import pandas as pd     
import numpy as np      

# Seed  sets it so random numbers are the same every time I run this to maintain accuracy.
np.random.seed(42)

def generate_patient_data(num_patients=1000):
    data = []
    
    # Loop 1000 times to create 1000 fake patients
    for _ in range(num_patients):
        
        # Logic: Is patient Young or Old
        # Setting it so 20% of the data is young people
        is_young = np.random.choice([True, False], p=[0.2, 0.8])
        
        if is_young:
            # Young Logic: Age 18-50, most likely bicuspid(congenital)
            age = np.random.randint(18, 50)
            etiology = 'Bicuspid' 
        else:
            # Old Logic: Age 50-95. mostly calcific (wear & tear), but some bicuspid
            age = np.random.randint(50, 95)
            etiology = np.random.choice(['Calcific', 'Bicuspid'], p=[0.9, 0.1])

        sex = np.random.choice(['Male', 'Female'])
        bmi = np.random.normal(28, 5) # Normal distribution centered at 28 (slightly overweight avg)
        
        # --- CLINICAL MEASUREMENTS ---
        
        # Adding noise to simulate real world variability
        noise = np.random.normal(0, 0.2)
        
        # Logic: Calculate AVA
        if etiology == 'Bicuspid':
            # Bicuspid valves start worse and degrade differently than Calcific
            base_ava = np.random.uniform(1.2, 3.0)
            ava = base_ava - (0.02 * (age - 10)) + noise
        else:
            # Calcific valves degrade purely based on old age
            ava = 3.5 - (0.04 * (age - 50)) + noise 

        # Clamp: Keep the numbers realistic (min 0.6, max 4.0)
        ava = max(0.6, min(4.0, ava)) 
        
        # Logic: Calculate Mean Gradient (Pressure)
        # Bernoulli: Smaller area = Higher pressure
        mean_gradient = (4.0 / ava)**2 * 2.5 + np.random.normal(0, 5)
        
        # Logic: LVEF (How strong the heart pumps). Normal is roughly 60%.
        lvef = np.random.normal(60, 10)
        
        # --- TARGET 1: SEVERITY (Classification) ---
        # Standard medical guidelines for Stenosis
        if ava > 1.5: severity = 'Mild'
        elif ava > 1.0: severity = 'Moderate'
        else: severity = 'Severe'
            
        # --- TARGET 2: SURGERY TYPE (Multi-Class Classification) ---
        # Deciding what surgery works best based on age
        if age < 50:
            # Young patients get the "Ross Procedure" or "Mechanical" for life expectancy
            recommendation = 'Ross_Procedure' if np.random.random() > 0.7 else 'Mechanical'
        elif age < 65:
            recommendation = 'Mechanical' # Lasts longer, but need blood thinners
        elif age < 75:
            recommendation = 'Bioprosthetic' # Tissue valve, no blood thinners needed
        else:
            recommendation = 'TAVR' # Less invasive for elderly patients

        # --- TARGET 3: TIMELINE (Regression) ---
        # Logic: Bicuspid valves might progress faster due to turbulence
        progression_rate = 0.12 if etiology == 'Bicuspid' else 0.1
        
        if ava <= 1.0:
            years_until_surgery = 0 # Surgery needed immediately
        else:
            # Math: (Current Area - Critical Area) / Rate of Decay
            years_until_surgery = (ava - 1.0) / progression_rate
            # Add randomness (+/- 1 year)
            years_until_surgery += np.random.normal(0, 1) 
            years_until_surgery = max(0, round(years_until_surgery, 1))

        # Add this patient to the list
        data.append([age, sex, bmi, etiology, ava, mean_gradient, lvef, severity, recommendation, years_until_surgery])
        
    # Convert list to DataFrame and label the columns
    columns = ['Age', 'Sex', 'BMI', 'Etiology', 'AVA_cm2', 'Mean_Gradient_mmHg', 'LVEF_percent', 'Severity', 'Surgery_Recommendation', 'Years_Until_Surgery']
    return pd.DataFrame(data, columns=columns)

df = generate_patient_data()
df.to_csv('aortic_valve_data.csv', index=False)
print("SUCCESS: Data updated")