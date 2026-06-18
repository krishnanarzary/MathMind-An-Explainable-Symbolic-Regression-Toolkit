# symbolic.py  -- FAST PySR config for demo
import numpy as np
from pysr import PySRRegressor

def run_pysr(X_train, y_train, niterations=20, progress=False):
    X_np = np.array(X_train)
    y_np = np.array(y_train)

    model = PySRRegressor(
        niterations=niterations,
        maxsize=12,
        binary_operators=["+", "*"],   # fast
        unary_operators=["sin", "cos"],# fast
        select_k_features=3,          # only top 3 features
        turbo=True,                   # speed mode
        progress=progress,
    )

    model.fit(X_np, y_np)
    return model
