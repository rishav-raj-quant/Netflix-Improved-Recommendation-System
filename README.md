# Recommendation System Experiments

This repository contains a set of recommendation-system experiments, including a PyTorch matrix-factorisation model, data-preparation utilities, evaluation functions, notebooks/scripts and a small API example.

## Main implementation

- `src/models/model.py` — base recommender class and matrix-factorisation model with user/item embeddings and bias terms.
- `src/train.py` — training loop, configuration loading, early stopping and model saving.
- `src/preprocessing/preprocess.py` — ratings-data loading, cleaning, ID encoding and splitting.
- `src/evaluation/evaluate.py` — RMSE, MAE and ranking metrics such as Precision@K and Recall@K.
- `src/api/main.py` and `applications/01_Recommendation_Service_API.py` — API examples.
- `notebooks/` — Python scripts covering EDA, collaborative and content-based filtering, hybrid ideas, evaluation and related topics.
- `tests/test_model.py` — unit tests for the matrix-factorisation model.

## Data

The repository does not include the ratings dataset. The training configuration expects a local data file; set the path in `config.yaml` to a dataset you are permitted to use. The notebook scripts may have their own input assumptions, so check each one before running it.

## Run

Install the packages in `requirements.txt`, review `config.yaml`, and run the training script from the repository root:

```bash
python src/train.py --config config.yaml
```

Open the scripts in `notebooks/` with Python or Jupyter as appropriate. Run the model tests with `pytest`.

## Results and limitations

The previous README and `EXPERIMENTS_RESULTS.md` included dataset sizes, model scores, GPU timings, throughput and A/B test improvements. The repository does not include the dataset, experiment logs or external A/B test evidence needed to reproduce those figures. They have been removed from the results summary rather than presented as measured outcomes.

The current training script uses a train/test split and uses the test loader during early stopping. A stronger evaluation should create a separate validation set and keep the final test set untouched until model selection is complete. The project also needs a documented dataset licence and a reproducible run configuration before results can be compared.

This is a recommendation-system learning project, not Netflix's internal recommender and not a production service.
