# Global importance from local Shapley values

**Question:** Does averaging many local explanations agree with permutation importance?

## Result

![result](figure.png)

| feature | mean_abs_shapley | permutation |
|---|---|---|
| proline | 0.4355 | 0.31 |
| flavanoids | 0.0817 | 0.0622 |
| ash | 0.0 | 0.0 |
| malic_acid | 0.0 | 0.0 |
| alcohol | 0.0 | 0.0 |
| magnesium | 0.0 | 0.0 |
| alcalinity_of_ash | 0.0 | 0.0 |
| nonflavanoid_phenols | 0.0 | 0.0 |
| total_phenols | 0.0 | 0.0 |
| proanthocyanins | 0.0 | 0.0 |
| color_intensity | 0.0 | 0.0 |
| hue | 0.0 | 0.0 |
| od280/od315_of_diluted_wines | 0.0 | 0.0 |

Proline carries most of the model, then flavanoids. Several columns get exactly zero because the boosted trees never split on them.

## Run it

```bash
pip install -r requirements.txt
python -m unittest -v
python experiment.py
```

`notebook.ipynb` is the same thing as a self-contained Kaggle notebook. No downloads needed.

## Keep in mind

Mean absolute Shapley value and permutation importance measure different things, so some disagreement is expected.

This is a small teaching study. The numbers describe this setup only, and an explanation of a
model is not evidence that a feature causes anything.
