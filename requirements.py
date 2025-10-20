# requirements.txt
requirements = """
streamlit>=1.28.0
pandas>=1.5.0
numpy>=1.21.0
scikit-learn>=1.0.0
matplotlib>=3.5.0
seaborn>=0.11.0
plotly>=5.0.0
joblib>=1.1.0
"""

with open('requirements.txt', 'w') as f:
    f.write(requirements)

print("📋 requirements.txt created!")