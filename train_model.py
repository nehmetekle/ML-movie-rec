import argparse
import pickle
from pathlib import Path

import pandas as pd
from surprise import Dataset, Reader, SVD
from surprise.accuracy import rmse
from surprise.model_selection import train_test_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the movie recommender (Surprise SVD).")
    parser.add_argument(
        "--ratings-path",
        type=Path,
        default=Path("data/u.data"),
        help="Path to MovieLens ratings file (tab-separated).",
    )
    parser.add_argument(
        "--output-model",
        type=Path,
        default=Path("model.pkl"),
        help="Where to write the trained model pickle.",
    )
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split size (0-1).")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed.")
    parser.add_argument("--n-factors", type=int, default=50, help="SVD latent factors.")
    parser.add_argument("--n-epochs", type=int, default=20, help="SVD training epochs.")
    parser.add_argument("--lr-all", type=float, default=0.005, help="Global learning rate.")
    parser.add_argument("--reg-all", type=float, default=0.02, help="Global regularization.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    ratings = pd.read_csv(
        args.ratings_path,
        sep="\t",
        names=["user_id", "item_id", "rating", "timestamp"],
    )

    reader = Reader(rating_scale=(1, 5))
    data = Dataset.load_from_df(ratings[["user_id", "item_id", "rating"]], reader)
    trainset, testset = train_test_split(
        data, test_size=args.test_size, random_state=args.random_state
    )

    model = SVD(
        n_factors=args.n_factors,
        n_epochs=args.n_epochs,
        lr_all=args.lr_all,
        reg_all=args.reg_all,
        random_state=args.random_state,
    )
    model.fit(trainset)

    predictions = model.test(testset)
    rmse(predictions, verbose=True)

    args.output_model.parent.mkdir(parents=True, exist_ok=True)
    with args.output_model.open("wb") as f:
        pickle.dump(model, f)
    print(f"Saved model to {args.output_model}")


if __name__ == "__main__":
    main()
