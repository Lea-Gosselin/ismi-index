import numpy as np
from scipy.optimize import minimize

# Max. E[SR | S_t] optimal weights
def xStar(Sig, R, rf):
    ''' 
        R : monthly returns 
        rf : monthly risk-free asset returns
        Mu : Excess return
        Sig : Variance-covariance matrix
    '''
    Mu = R - rf
    X = np.linalg.inv(Sig) @ Mu
    X = X / X.sum()
    
    # Annualised metrics
    print("Sum of weights:", X.sum())
    print("Expected portfolio return:", 12 * (X @ R))
    print("Expected excess return:", 12 * (X @ Mu))
    print("Expected volatility:", np.sqrt(12 * (X @ Sig @ X)))
    print("Sharpe ratio:", np.sqrt(12) * (X @ Mu) / np.sqrt(X @ Sig @ X))

    return X

# Optimiser for non-concave functions and inequality constraints
def xStarOpt(Sig, R, rf, printRes=True):
    ''' 
        R : monthly returns 
        rf : monthly risk-free asset returns
        Mu : Excess return
        Sig : Variance-covariance matrix
    '''
    
    Mu = R - rf
    N = len(Mu)

    # Objective: Negative Sharpe ratio
    def objective(X):
        return -(X @ Mu) / np.sqrt(X @ Sig @ X)

    res = minimize(
        objective,
        x0=np.ones(N) / N,
        method="SLSQP",
        bounds=[(-1, 1)] * N, 
        constraints={
            "type": "eq",
            "fun": lambda X: X.sum() - 1
        },
        options={
            "ftol": 1e-12,
            "maxiter": 1000
        }
    )

    if not res.success:
        raise RuntimeError(res.message)
    X = res.x
    
    # Annualised metrics
    if printRes:
        print("Sum of weights:", X.sum())
        print("Expected portfolio return:", 12 * (X @ R))
        print("Expected excess return:", 12 * (X @ Mu))
        print("Expected volatility:", np.sqrt(12 * (X @ Sig @ X)))
        print("Sharpe ratio:", np.sqrt(12) * (X @ Mu) / np.sqrt(X @ Sig @ X))
    
    return X