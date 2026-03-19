from fastapi import FastAPI, HTTPException
import pickle
import pandas as pd

app = FastAPI()

# Load model
model = pickle.load(open("model.pkl", "rb"))

# Load dataset
ratings = pd.read_csv("data/u.data", sep="\t", names=["user_id", "item_id", "rating", "timestamp"])
known_users = set(ratings["user_id"].unique())
all_items = ratings["item_id"].unique().tolist()

@app.get("/")
def home():
    return {"message": "Movie Recommender API is running"}

@app.get("/recommend/{user_id}")
def recommend(user_id: int, top_n: int = 5):
    # Check user exists
    if user_id not in known_users:
        raise HTTPException(status_code=404, detail=f"User ID {user_id} not found")
    predictions = []

    for item in all_items:
        try:
            pred = model.predict(user_id, item)
            predictions.append((int(item), pred.est))  # <-- convert item to int
        except Exception:
            # Skip items that cause prediction errors
            continue

    # Sort by estimated rating descending
    predictions.sort(key=lambda x: x[1], reverse=True)

    # Take top N items
    top_items = [int(item) for item, _ in predictions[:top_n]]  # <-- convert again to int

    return {
        "user_id": int(user_id),   # also convert user_id to int
        "recommendations": top_items
    }
