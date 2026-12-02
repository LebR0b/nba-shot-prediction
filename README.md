# Predicting NBA Shot Outcomes (2024-25 Season)

A machine learning project that predicts whether an NBA shot goes in based on where and when it was taken. Two models are implemented from scratch in NumPy, softmax regression and k-nearest neighbors, and compared against a baseline that predicts a miss for every shot.

## Data

`NBA_2025_Shots.csv` contains every field goal attempt from the 2024-25 NBA regular season (219,527 shots). It comes from the [NBA_Shots_04_25](https://github.com/DomSamangy/NBA_Shots_04_25) dataset by DomSamangy.

The models use shot location (`LOC_X`, `LOC_Y`, `SHOT_DISTANCE`), game time (`QUARTER`, `MINS_LEFT`, `SECS_LEFT`), shot type (2PT/3PT), and court zone to predict `SHOT_MADE`. A random sample of 15,000 shots is used for training and evaluation.

## Results

| Model | Test Accuracy |
|---|---|
| Baseline (always miss) | 52.8% |
| Softmax Regression | 62.4% |
| KNN (k = 151) | 61.9% |

## Running the Notebook

Requires Python 3.

```
pip install -r requirements.txt
jupyter notebook project.ipynb
```

Then run all cells. The full notebook takes about a minute.

## Files

- `project.ipynb`: data exploration, preprocessing, both models, and results
- `NBA_2025_Shots.csv`: 2024-25 shot data
- `requirements.txt`: Python packages used
