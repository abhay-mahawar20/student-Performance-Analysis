"""Phase 1: environment check. Chalao:  python test_setup.py"""
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
import joblib

print("Pandas      :", pd.__version__)
print("NumPy       :", np.__version__)
print("Matplotlib  :", matplotlib.__version__)
print("Seaborn     :", sns.__version__)
print("Scikit-learn:", sklearn.__version__)
print("Joblib      :", joblib.__version__)
try:
    import streamlit
    print("Streamlit   :", streamlit.__version__)
except ImportError:
    print("Streamlit   : NOT INSTALLED (pip install -r requirements.txt)")
print("\nSetup successful! Ab 'python main.py' chalao.")
