import sympy as sp
import numpy as np
from sympy import Add

def expr_to_terms(expr):
    """
    Decompose a sympy expression into additive terms.
    Returns list of sympy terms.
    """
    if isinstance(expr, Add):
        return list(expr.args)
    else:
        return [expr]

def compute_term_contributions(sympy_expr, X_df):
    """
    sympy_expr: sympy expression where variables are x0, x1, ...
    X_df: pandas DataFrame for dataset (columns x0..xn)
    Returns: list of (term_str, mean_abs_value, term_values_array)
    """
    terms = expr_to_terms(sympy_expr)
    contributions = []
    # create lambdified functions for each term
    variables = sorted(list(sympy_expr.free_symbols), key=lambda s: str(s))
    var_names = [str(v) for v in variables]  # e.g., ['x0','x1',...]

    # prepare data arrays in same order
    X_vals = np.column_stack([X_df[col].values for col in var_names]) if var_names else np.zeros((len(X_df), 0))

    for term in terms:
        try:
            f = sp.lambdify(variables, term, modules=["numpy"])
            # evaluate; if variables empty, f() returns scalar
            if len(variables) == 0:
                vals = np.array([float(f())] * len(X_df))
            else:
                # f expects separate args, so transpose columns
                vals = np.array(f(*[X_df[v].values for v in var_names]))
                vals = np.array(vals).reshape(-1)
        except Exception:
            # fallback: evaluate using subs row-wise (slower)
            vals = []
            for i in range(len(X_df)):
                subs = {v: X_df.loc[i, str(v)] for v in variables}
                try:
                    vals.append(float(term.evalf(subs=subs)))
                except Exception:
                    vals.append(0.0)
            vals = np.array(vals)

        mean_abs = float(np.mean(np.abs(vals)))
        contributions.append((str(term), mean_abs, vals))

    return contributions

def contributions_to_percent(contributions):
    """
    contributions: list of (term_str, mean_abs_value, vals)
    returns list of (term_str, percent, mean_abs_value)
    """
    means = [c[1] for c in contributions]
    total = sum(means) if sum(means) != 0 else 1.0
    percents = [100.0 * (m / total) for m in means]
    return [(contributions[i][0], percents[i], contributions[i][1]) for i in range(len(contributions))]
