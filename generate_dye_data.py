import pandas as pd
import numpy as np
import random
import os

def generate_data():
    np.random.seed(42)  # For reproducibility
    n_rows = 1000

    # 1. Generate features
    # initial_conc_mg_L (10-500)
    initial_conc = np.random.uniform(10, 500, n_rows).astype(np.float32)
    
    # lignin_dosage_g (0.1-2.0)
    lignin_dosage = np.random.uniform(0.1, 2.0, n_rows).astype(np.float32)
    
    # ph_level (2-10) - base generation
    ph_level = np.random.uniform(2, 10, n_rows).astype(np.float32)
    
    # contact_time_min (5-120)
    contact_time = np.random.uniform(5, 120, n_rows).astype(np.float32)
    
    # temperature_K (298, 308, 318)
    temperature = np.random.choice([298, 308, 318], n_rows).astype(np.float32)

    # 2. Generate Target (actual_qe_mg_g) using simplified Langmuir-style logic
    # qe is typically amount adsorbed per gram of adsorbent.
    # Logic: Higher Conc -> Higher qe (up to saturation)
    #        Optimal pH (let's say 6.0) -> Higher qe
    #        Higher Temp -> Higher qe (endothermic) or Lower (exothermic). Let's assume endothermic (positive correlation)
    #        More Dosage -> Lower qe (mass balance, crowding effect)
    
    # Simplified mechanics:
    # Q_max approx 100 mg/g
    # K_L approx 0.05
    
    # Effect of Concentration (Langmuir isotherm base)
    # q = Qmax * K * C / (1 + K * C)
    # We use initial_conc as proxy for equilibrium conc for the base curve shape
    # Adjusted constants to get reasonable qe values
    q_max_base = 150.0 
    k_l_base = 0.01
    base_qe = (q_max_base * k_l_base * initial_conc) / (1 + k_l_base * initial_conc)
    
    # Effect modifiers (multiplicative)
    
    # pH effect: Optimal around 6. Gaussian drop-off.
    # We want it to be significant but not zero out everything. Range 0.5 to 1.0
    ph_effect = 0.5 + 0.5 * np.exp(-0.5 * ((ph_level - 6) / 2.0)**2) 
    
    # Temp effect: Increase by 5% per 10 degrees above 298
    # 298 -> 1.0, 308 -> 1.05, 318 -> 1.10
    temp_effect = 1.0 + (temperature - 298) / 10.0 * 0.05
    
    # Dosage effect: Diminishing returns. qe = (C0 - Ce)V/m. larger m -> smaller qe typically.
    # We'll model it as inverse relation to sqrt of dosage
    # Range of sqrt(0.1) ~ 0.31 to sqrt(2.0) ~ 1.41. 
    # Let's normalize around dosage=1.0
    dosage_effect = 1.0 / np.sqrt(lignin_dosage)

    # Combine
    theoretical_qe = base_qe * ph_effect * temp_effect * dosage_effect
    
    # 3. Inject Noise
    # "inject exactly 12% random noise so that a future predictive model will hit roughly an 88% accuracy rate"
    # We inject noise proportional to the signal
    noise = np.random.normal(0, 0.12 * theoretical_qe, n_rows)
    actual_qe = theoretical_qe + noise
    
    # Clip to physical reality (qe >= 0)
    actual_qe = np.maximum(actual_qe, 0).astype(np.float32)

    # 4. Create DataFrame
    df = pd.DataFrame({
        'initial_conc_mg_L': initial_conc,
        'lignin_dosage_g': lignin_dosage,
        'ph_level': ph_level,
        'contact_time_min': contact_time,
        'temperature_K': temperature,
        'actual_qe_mg_g': actual_qe
    })

    # 5. Inject 20 Random NaNs in pH
    # We choose random indices
    if len(df) >= 20: 
        nan_indices = np.random.choice(df.index, 20, replace=False)
        df.loc[nan_indices, 'ph_level'] = np.nan
    else:
        nan_indices = []

    # 6. Inject 10 Extreme Outliers in pH (excluding NaN indices)
    # Let's verify we don't pick the same indices
    remaining_indices = list(set(df.index) - set(nan_indices if len(nan_indices) > 0 else []))
    if len(remaining_indices) >= 10:
        outlier_indices = np.random.choice(remaining_indices, 10, replace=False)
        # Outliers: e.g., 14 (very basic) or -1 (unphysical)
        outlier_values = np.random.choice([14.0, 15.0, -1.0, 0.0], 10)
        df.loc[outlier_indices, 'ph_level'] = outlier_values.astype(np.float32)
    else:
        outlier_indices = []

    # Save
    output_path = os.path.join(os.getcwd(), 'dye_data_1k.csv')
    df.to_csv(output_path, index=False)
    
    print(f"Generated dye_data_1k.csv with {len(df)} rows.")
    print("Columns:", df.columns.tolist())
    print(f"NaNs in ph_level: {df['ph_level'].isna().sum()}")
    print("Sample of first 5 rows:")
    print(df.head())

if __name__ == "__main__":
    generate_data()
