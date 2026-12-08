# Customer churn prediction

This lab uses 2,000 simulated telecom customer records to train a logistic regression model. The target, `churn`, is 1 when a customer leaves and 0 when they stay.

## Run the lab

Open PowerShell in this folder and run the following commands with Python 3.12.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.train
```

Training reads `data/raw/churn.csv`, prints five test scores and saves the fitted pipeline to `models/churn.joblib`. If the CSV is missing, the program generates it using seed 42.

Open [the notebook](notebooks/session1_student_lab.ipynb) to see the data, chart and results. To run it in VS Code, select the Python kernel from `.venv` and choose **Run All**. The [short report](report.md) explains the results in the context of a retention campaign.

