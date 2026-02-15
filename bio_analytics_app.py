import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import gradio as gr
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
import io

class BioAnalyticsSwarm:
    def __init__(self, csv_path):
        """
        Initialize the Swarm by loading the dataset.
        """
        try:
            self.raw_df = pd.read_csv(csv_path)
            self.df = self.raw_df.copy()
            self.model = None
            self.metrics = {}
        except FileNotFoundError:
            raise FileNotFoundError(f"Dataset not found at {csv_path}. Please run generate_dye_data.py first.")

    def agent_1_data_cleaner(self):
        """
        Agent 1 (Data Cleaner): 
        - Drops NaN values.
        - Filters out ph_level outside 0-14.
        """
        initial_count = len(self.df)
        
        # 1. Drop NaNs
        self.df = self.df.dropna()
        nan_dropped_count = initial_count - len(self.df)
        
        # 2. Filter pH
        # We assume 'ph_level' exists
        if 'ph_level' in self.df.columns:
            pre_ph_filter_count = len(self.df)
            self.df = self.df[(self.df['ph_level'] >= 0) & (self.df['ph_level'] <= 14)]
            ph_outliers_count = pre_ph_filter_count - len(self.df)
        else:
            ph_outliers_count = 0
            
        final_count = len(self.df)
        
        report = (
            f"**Agent 1 (Data Cleaner) Report:**\n"
            f"- Initial Row Count: {initial_count}\n"
            f"- Rows Dropped (NaN): {nan_dropped_count}\n"
            f"- Rows Dropped (pH Outliers <0 or >14): {ph_outliers_count}\n"
            f"- Final Cleaned Row Count: {final_count}\n"
            f"- Status: CLEANING COMPLETE"
        )
        return report

    def agent_2_scientist(self):
        """
        Agent 2 (The Scientist):
        - Calculates Separation Factor (RL) using Langmuir logic.
        - RL = 1 / (1 + KL * C0)
        - Reports samples in 'favorable' regime (0 < RL < 1).
        - Assumes KL = 0.01 L/mg based on generation logic.
        """
        if self.df is None or len(self.df) == 0:
            return "Error: Data not cleaned or empty."

        k_l = 0.01  # Langmuir constant
        
        # RL Calculation
        # C0 is 'initial_conc_mg_L'
        try:
            c0 = self.df['initial_conc_mg_L']
            rl = 1.0 / (1.0 + k_l * c0)
            self.df['R_L'] = rl
            
            # Count Favorable (0 < RL < 1)
            favorable_mask = (self.df['R_L'] > 0) & (self.df['R_L'] < 1)
            num_favorable = favorable_mask.sum()
            total_samples = len(self.df)
            percent_favorable = (num_favorable / total_samples) * 100
            
            report = (
                f"**Agent 2 (The Scientist) Report:**\n"
                f"- Langmuir Constant (K_L): {k_l} L/mg\n"
                f"- Analysis Metric: Separation Factor (R_L)\n"
                f"- Favorable Samples (0 < R_L < 1): {num_favorable} / {total_samples}\n"
                f"- Favorability Rate: {percent_favorable:.2f}%\n"
                f"- Interpretation: {('High adsorption favorability.' if percent_favorable > 90 else 'Moderate/Low favorability.')}"
            )
            return report
        except KeyError as e:
            return f"Error: Missing column for Scientist Agent: {e}"

    def agent_3_interpreter(self):
        """
        Agent 3 (The Interpreter):
        - Trains RandomForestRegressor (max_depth=10, n_jobs=-1).
        - Predicts actual_qe_mg_g.
        - Reports R2 and RMSE.
        """
        if self.df is None or len(self.df) == 0:
            return "Error: Data not ready for modeling."
            
        feature_cols = ['initial_conc_mg_L', 'lignin_dosage_g', 'ph_level', 'contact_time_min', 'temperature_K']
        target_col = 'actual_qe_mg_g'
        
        # Check columns exist
        missing_cols = [c for c in feature_cols + [target_col] if c not in self.df.columns]
        if missing_cols:
            return f"Error: Missing columns for Interpreter: {missing_cols}"
            
        X = self.df[feature_cols]
        y = self.df[target_col]
        
        # Split 80/20
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Train
        self.model = RandomForestRegressor(max_depth=10, n_jobs=-1, random_state=42)
        self.model.fit(X_train, y_train)
        
        # Predict
        y_pred = self.model.predict(X_test)
        
        # Metrics
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        
        self.metrics = {'R2': r2, 'RMSE': rmse}
        
        report = (
            f"**Agent 3 (The Interpreter) Report:**\n"
            f"- Model: RandomForestRegressor (max_depth=10)\n"
            f"- Training samples: {len(X_train)}\n"
            f"- Test samples: {len(X_test)}\n"
            f"- **R² Accuracy**: {r2:.4f} (Target ~0.88)\n"
            f"- **RMSE Error**: {rmse:.4f} mg/g\n"
            f"- Status: MODEL TRAINED & EVALUATED"
        )
        return report

    def agent_4_ui_builder(self):
        """
        Agent 4 (UI Builder): 
        - Generates 'Kinetic Overlay Plot'.
        - Helper to return the plot figure.
        """
        if self.df is None or len(self.df) == 0:
            fig, ax = plt.subplots()
            ax.text(0.5, 0.5, "No Data Available", ha='center')
            return fig
            
        # Kinetic Overlay Plot: Contact Time vs Adsorption Capacity (qe), colored by Temp
        fig, ax = plt.subplots(figsize=(8, 6))
        scatter = ax.scatter(
            self.df['contact_time_min'], 
            self.df['actual_qe_mg_g'], 
            c=self.df['temperature_K'], 
            cmap='viridis', 
            alpha=0.6,
            edgecolors='w'
        )
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Temperature (K)')
        
        ax.set_title('Kinetic Overlay Plot: Adsorption Kinetics')
        ax.set_xlabel('Contact Time (min)')
        ax.set_ylabel('Adsorption Capacity qe (mg/g)')
        ax.grid(True, linestyle='--', alpha=0.5)
        
        return fig

def run_application():
    # Initialize the Swarm
    csv_path = 'dye_data_1k.csv'
    
    # We define the Gradio interface
    with gr.Blocks(title="BioAnalytics Swarm Dashboard") as demo:
        gr.Markdown("# 🧬 BioAnalytics Swarm: Intelligent Lignin Valorization")
        gr.Markdown("Auto-generating insights from experimental wet-lab data using a multi-agent system.")
        
        with gr.Row():
            run_btn = gr.Button("🚀 Run Analysis Pipeline", variant="primary")
            
        with gr.Row():
            with gr.Column(scale=1):
                cleaner_output = gr.Markdown("Waiting for Cleaner Agent...")
                scientist_output = gr.Markdown("Waiting for Scientist Agent...")
                interpreter_output = gr.Markdown("Waiting for Interpreter Agent...")
            
            with gr.Column(scale=2):
                plot_output = gr.Plot(label="Kinetic Overlay Plot")
        
        def processing_pipeline():
            # Re-initialize to ensure fresh state on each run
            swarm = BioAnalyticsSwarm(csv_path)
            
            # Agent 1
            cleaner_res = swarm.agent_1_data_cleaner()
            
            # Agent 2
            scientist_res = swarm.agent_2_scientist()
            
            # Agent 3
            interpreter_res = swarm.agent_3_interpreter()
            
            # Agent 4 (Plot)
            plot_res = swarm.agent_4_ui_builder()
            
            return cleaner_res, scientist_res, interpreter_res, plot_res

        run_btn.click(
            fn=processing_pipeline,
            inputs=[],
            outputs=[cleaner_output, scientist_output, interpreter_output, plot_output]
        )

    demo.launch(share=False)

if __name__ == "__main__":
    run_application()
