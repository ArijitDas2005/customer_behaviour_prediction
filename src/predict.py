from __future__ import annotations

import argparse

from src.model_utils import load_or_train_model, predict_customer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict customer purchase behavior.")
    parser.add_argument("--age", type=int, required=True)
    parser.add_argument("--gender", type=str, required=True)
    parser.add_argument("--income", type=float, required=True)
    parser.add_argument("--spending-score", type=float, required=True)
    parser.add_argument("--previous-purchases", type=int, required=True)
    parser.add_argument("--time-on-website", type=float, required=True)
    parser.add_argument("--pages-viewed", type=int, required=True)
    parser.add_argument("--discount-sensitivity", type=float, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model, _ = load_or_train_model()
    _, result = predict_customer(
        model,
        {
            "Age": args.age,
            "Gender": args.gender,
            "AnnualIncome": args.income,
            "SpendingScore": args.spending_score,
            "PreviousPurchases": args.previous_purchases,
            "TimeOnWebsite": args.time_on_website,
            "PagesViewed": args.pages_viewed,
            "DiscountSensitivity": args.discount_sensitivity,
        },
    )
    print(f"Customer will purchase: {result}")


if __name__ == "__main__":
    main()
