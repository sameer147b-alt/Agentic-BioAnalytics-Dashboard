# 🧬 Agentic BioAnalytics Dashboard

A Gradio dashboard that cleans a dye-adsorption dataset, calculates the Langmuir separation factor, trains a Random Forest model and plots the results.

**The data is simulated.** `generate_dye_data.py` creates all 1,000 rows from a Langmuir-style formula plus random noise. The R² of 0.91 shows how well the model recovers that formula, not how it would perform on real lab measurements. The app's heading and screenshots say "experimental wet-lab data", but no lab data is used.

## Run it

```bash
pip install pandas numpy matplotlib seaborn scikit-learn gradio
python bio_analytics_app.py
```

See [assets/explanation.md](assets/explanation.md) for a walkthrough of the dashboard.
