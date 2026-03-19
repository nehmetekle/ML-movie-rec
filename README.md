# ML Movie Recommender (Surprise SVD + FastAPI)

Movie recommendation system trained on MovieLens ratings using a matrix-factorization model (Surprise `SVD`) and served via a FastAPI endpoint.

## Train the model

```bash
python3 train_model.py --ratings-path data/u.data --output-model model.pkl
```

## Run the API locally

```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

Example request:

```bash
curl "http://localhost:8000/recommend/1?top_n=5"
```

## Docker

Build + run:

```bash
docker build -t ml-movie-rec .
docker run --rm -p 8000:8000 ml-movie-rec
```

## Core files

- Training: `train_model.py`
- Serving: `api/app.py`
- Containerization: `Dockerfile`
