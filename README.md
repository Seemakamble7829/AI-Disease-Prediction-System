# AI Disease Prediction System using Symptoms

## Project Description

This is a simple, end-to-end machine learning project that predicts a disease from a set of binary symptom inputs.
It is intended as a portfolio piece that's easy to understand for students and demonstrates data loading, model training,
model persistence, and a lightweight web UI using Streamlit.

## Real-world use case

Healthcare triage tools can use symptom checkers to help prioritize patients for further evaluation. This project
demonstrates the basic building blocks: feature collection (symptoms), a classification model, and an interactive UI.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit

## Project Structure

AI-Disease-Prediction
│
├── dataset
│   └── disease_dataset.csv
│
├── model
│   └── train_model.py
│
├── saved_model
│   └── model.pkl (created after running training)
│
├── app.py
├── requirements.txt
└── README.md

## Installation Instructions

1. Clone or download the project into a folder.
2. Create a virtual environment (recommended).
3. Install dependencies.

Example (Windows PowerShell):

```powershell
# Create venv
python -m venv .venv
# Activate
.\.venv\Scripts\Activate.ps1
# Install packages
python -m pip install -r requirements.txt
```

## How to Train the Model

Run the training script to train a Decision Tree and save the trained model to `saved_model/model.pkl`:

```powershell
python model\train_model.py
```

The script will print the test accuracy and save the model.

## How to Run the Streamlit App

After training (so `saved_model/model.pkl` exists), start the Streamlit app:

```powershell
streamlit run app.py
```

This will open a browser window with the UI where you can select symptoms and predict a disease.

## Example Output

- Predicted disease: Flu
- Prediction confidence: 87.50%

### Quick preview

Below is a small screenshot-style preview of the Streamlit UI (interactive controls on the left, prediction on the right):

![Streamlit UI preview](assets/streamlit_ui.png)


## Future Improvements

- Use a larger, real-world dataset with more diseases and better feature engineering.
- Add explainability (feature importances, SHAP) to show why the model made a prediction.
- Add user authentication and logging for a deployed app.
- Try more models (RandomForest, XGBoost) and compare performance.

## VS Code Run Instructions

1. Open the project folder in VS Code.
2. Create and activate a Python virtual environment.
3. Install dependencies with `python -m pip install -r requirements.txt`.
4. Train the model: `python model\train_model.py`.
5. Run the Streamlit app: `streamlit run app.py`.

Make sure Python (3.8+) is installed and available in PATH.
