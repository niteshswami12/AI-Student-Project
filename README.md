# Student Performance Prediction System

A machine learning web app that predicts a student's final exam score from study habits, attendance and past marks. Built with Python, scikit-learn and Streamlit.

## Files
- `app.py` - complete source code (data cleaning, model training, Streamlit app)
- `student_performance.csv` - dataset (600 students, synthetic)
- `requirements.txt` - Python libraries needed
- `Project_Report.pdf` - project overview, results and screenshots

## How to run
```
pip install -r requirements.txt
streamlit run app.py
```

## What it does
- **Predict** tab: enter student details, get predicted score, grade and suggestions
- **Explore data** tab: dataset preview and charts
- **Model performance** tab: Linear Regression vs Random Forest (R2 and MAE)
