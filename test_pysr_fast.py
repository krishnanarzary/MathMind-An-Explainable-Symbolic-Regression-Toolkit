# test_pysr_fast.py
import numpy as np
from symbolic import run_pysr

X = 2 * np.random.randn(120, 5)
y = 2.5382 * np.cos(X[:, 3]) + X[:, 0] ** 2 - 0.5

print("Starting fast PySR test (niterations=20)...")
model = run_pysr(X, y, niterations=20, progress=False)
print("Done. Best equation:")
print(model.get_best())
