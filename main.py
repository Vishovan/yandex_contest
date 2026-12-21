import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import QuantileTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

train = pd.read_csv('train_with_target.csv')
test = pd.read_csv('test_without_target.csv')

X_train = train[['feature_1', 'feature_2']].replace([np.inf, -np.inf], np.nan)
y_train = train['target'].values
X_test = test[['feature_1', 'feature_2']].replace([np.inf, -np.inf], np.nan)

imputer = SimpleImputer(strategy='median')
X_train_clean = imputer.fit_transform(X_train)
X_test_clean = imputer.fit_transform(X_test)

qt = QuantileTransformer(n_quantiles=1000, output_distribution='uniform', random_state=42)
X_train_scaled = qt.fit_transform(X_train_clean)
X_test_scaled = qt.fit_transform(X_test_clean)

lr = LogisticRegression(random_state=42, C=1.0)
lr.fit(X_train_scaled, y_train)

rf = RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42)
rf.fit(X_train_scaled, y_train)

probs_lr = lr.predict_proba(X_test_scaled)[:, 1]
probs_rf = rf.predict_proba(X_test_scaled)[:, 1]

final_probs = (probs_lr + probs_rf) / 2.0

n = len(final_probs)
order = np.argsort(final_probs)
final_balanced = np.zeros(n, dtype=int)

final_balanced[order[:n//2]] = 1
final_balanced[order[n//2:]] = 2

test['target'] = final_balanced
test[['target']].to_csv('test_target_only.csv', index=False)