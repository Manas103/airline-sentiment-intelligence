"""End-to-end training pipeline: generate data → fine-tune DistilBERT → save model."""
import argparse
import json
from pathlib import Path

from data.generate_data import generate
from src.classifier import train


def main():
    parser = argparse.ArgumentParser(description="Train airline sentiment classifier")
    parser.add_argument("--n-reviews", type=int, default=15000, help="Number of synthetic reviews")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--output-dir", type=str, default="models/sentiment")
    parser.add_argument("--skip-datagen", action="store_true",
                        help="Skip data generation if data/reviews.csv already exists")
    args = parser.parse_args()

    data_path = Path("data/reviews.csv")
    if not args.skip_datagen or not data_path.exists():
        print(f"Generating {args.n_reviews} synthetic airline reviews...")
        Path("data").mkdir(exist_ok=True)
        df = generate(args.n_reviews)
        df.to_csv(data_path, index=False)
        print(f"Saved {len(df)} reviews to {data_path}")
        print(df["sentiment"].value_counts().to_string())
    else:
        print(f"Using existing dataset at {data_path}")

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    print(f"\nFine-tuning DistilBERT for {args.epochs} epochs...")
    metrics = train(
        data_path=str(data_path),
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )

    print("\n" + "=" * 60)
    print("Training complete.")
    print(f"  Accuracy : {metrics.get('eval_accuracy', 0):.4f}")
    print(f"  F1 macro : {metrics.get('eval_f1_macro', 0):.4f}")
    print(f"  F1 weighted: {metrics.get('eval_f1_weighted', 0):.4f}")
    print(f"  Model saved to: {args.output_dir}/")


if __name__ == "__main__":
    main()
