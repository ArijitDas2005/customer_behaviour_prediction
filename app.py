from __future__ import annotations

from flask import Flask, render_template, request

from src.model_utils import load_or_train_model, predict_customer


app = Flask(__name__)


def default_form_data() -> dict:
    return {
        "age": 30,
        "gender": "Male",
        "income": 50000,
        "spending_score": 70,
        "previous_purchases": 6,
        "time_on_website": 14,
        "pages_viewed": 18,
        "discount_sensitivity": 0.6,
    }


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    form_data = default_form_data()
    model, metadata = load_or_train_model()

    if request.method == "POST":
        form_data = {
            "age": int(request.form["age"]),
            "gender": request.form["gender"],
            "income": float(request.form["income"]),
            "spending_score": float(request.form["spending_score"]),
            "previous_purchases": int(request.form["previous_purchases"]),
            "time_on_website": float(request.form["time_on_website"]),
            "pages_viewed": int(request.form["pages_viewed"]),
            "discount_sensitivity": float(request.form["discount_sensitivity"]),
        }

        _, prediction = predict_customer(
            model,
            {
                "Age": form_data["age"],
                "Gender": form_data["gender"],
                "AnnualIncome": form_data["income"],
                "SpendingScore": form_data["spending_score"],
                "PreviousPurchases": form_data["previous_purchases"],
                "TimeOnWebsite": form_data["time_on_website"],
                "PagesViewed": form_data["pages_viewed"],
                "DiscountSensitivity": form_data["discount_sensitivity"],
            },
        )

    return render_template(
        "index.html",
        prediction=prediction,
        form_data=form_data,
        model_name=metadata.get("best_model", "Not trained"),
        accuracy=metadata.get("accuracy", 0),
        training_rows=metadata.get("training_rows", 0),
    )


if __name__ == "__main__":
    app.run(debug=True)
