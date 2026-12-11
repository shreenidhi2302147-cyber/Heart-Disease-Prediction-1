# Run the Streamlit application (Windows / VS Code)

1. Extract this ZIP file.
2. Open the `heart_disease_prediction` folder in VS Code.
3. Open Terminal in VS Code and run:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run streamlit_app.py
```

The browser opens the application. If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that terminal, then activate again.

## Included features
- Patient clinical input form with the 13 UCI attributes
- Prediction using the supplied Logistic Regression or Random Forest model
- Model evaluation on the existing stratified 80/20 test split
- Accuracy, precision, recall, F1-score, ROC-AUC, and confusion matrix
- Project overview

## Project notes
- The Flask application, Flask HTML templates, old virtual environment, and runtime SQLite database have been removed from this Streamlit-only package.
- The dataset, preprocessing, model training/evaluation scripts, trained models, and training metadata are retained.
- The project uses the original UCI Cleveland dataset (303 records, 13 features), not `Heart_2020_Cleaned.csv`.
- This is an academic demonstration, not a medical diagnostic tool.
