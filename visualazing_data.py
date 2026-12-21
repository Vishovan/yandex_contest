import numpy as np
import pandas as pd

X = pd.read_csv(
    'test_without_target.csv'
)[['feature_1','feature_2']].to_numpy(np.float64)

center = X.mean(axis=0)

dist = np.sum((X - center) ** 2, axis=1)

print(dist.min())
print(dist.max())
print(np.isfinite(dist).all())