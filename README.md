# Predicting Customer Purchase Behavior using Machine Learning

This project predicts whether a customer is likely to purchase a product based on demographic and behavioral features such as age, gender, annual income, time on site, previous purchases, and spending score. It includes a Flask web application, making it suitable for internship submission and live demonstration.

## Project Flow

Dataset -> Data Cleaning -> Feature Engineering -> Model Training -> Prediction -> Evaluation -> Web Deployment

## Features Used

- `Age`
- `Gender`
- `AnnualIncome`
- `SpendingScore`
- `PreviousPurchases`
- `TimeOnWebsite`
- `PagesViewed`
- `DiscountSensitivity`
- `Purchased` (target: `0 = No`, `1 = Yes`)

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Flask

## Project Structure

```text
.
|-- app.py
|-- data/
|   `-- customer_purchase_data.csv
|-- models/
|-- outputs/
|-- static/
|   `-- style.css
|-- templates/
|   `-- index.html
|-- src/
|   |-- model_utils.py
|   |-- predict.py
|   `-- train_model.py
`-- requirements.txt
```

## How to Run

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Train the model:

```bash
python -m src.train_model
```

3. Start the Flask web app:

```bash
python app.py
```

4. Open this in your browser:

```text
http://127.0.0.1:5000
```

5. Optional command-line prediction:

```bash
python -m src.predict --age 30 --gender Male --income 50000 --spending-score 70 --previous-purchases 6 --time-on-website 14 --pages-viewed 18 --discount-sensitivity 0.6
```

## Web App Features

- Clean browser-based input form
- Purchase prediction result
- Model name and accuracy displayed in the UI
- Automatic model training if saved artifacts are missing
- Presentation-ready layout for internship demo

## What the ML Pipeline Does

- Loads the dataset
- Handles preprocessing for numeric and categorical features
- Scales numeric data and encodes gender
- Trains:
  - Logistic Regression
  - Decision Tree Classifier
- Selects the best-performing model
- Generates:
  - Confusion matrix plot
  - EDA plots
  - Classification report

## Why This Project Matters

This project demonstrates:

- data preprocessing
- exploratory data analysis
- binary classification
- model evaluation
- model deployment with Flask
- business relevance for marketing and e-commerce

## Notes

- A sample dataset is included so the project works immediately.
- You can later replace `data/customer_purchase_data.csv` with a Kaggle dataset using the same or similar columns.
- For an internship demo, show the web app along with the plots generated in `outputs/`.
