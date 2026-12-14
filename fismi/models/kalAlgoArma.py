import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
from scipy.linalg import solve
from statsmodels.tsa.arima_process import arma_acf, arma_pacf

def get_parameters(X0, cMu=True, cRho=True):
    """
    Parameters of the state-space model
    Parameters
    ----------
    X0 : [mu, rho_bar, a1, a2, ..., aq, v, w]
    cMu : False means mu = 0
    cRho : False means rho_bar = 0

    Returns
    -------
    mu      : float
    rho_bar : float
    a1      : float
    ...
    aq      : float
    v       : float
    w       : float
    """
    
    i=0
    q=len(X0)
    
    # Long-run inflation
    if cMu:
        mu = X0[0]
        i += 1
    else: 
        mu = 0

    # Long-run persistence
    if cRho:
        rho_bar = X0[i]
        i += 1
    else:
        rho_bar = 0
    
    # MA component
    F = X0[i:-2]
    q = len(F)

    # Measurement innovation variance
    sigma_e = X0[-2]
    e = sigma_e**2
    
    # State innovation variance
    sigma_u = X0[-1]
    u = sigma_u**2

    # State innovation matrix
    Q = np.diag([u, e])

    return mu, rho_bar, F, Q, e, u, q

# Filter...
def kalman_filter_inflation(X0, pi, cRho=True, cMu=True, return_loglik=False):
    # ---------------------------------------------------------
    # Consistency checks and data management
    # ---------------------------------------------------------
    mu, rho_bar, F, Q, e, u, q = get_parameters(X0, cMu, cRho)
    pi = np.asarray(pi, dtype=float).ravel()
    
    # # Introduction de chocs de volatilité / moyenne déterministes
    # dates = pi.index

    # regime = np.select(
    #     [
    #         dates < "1984-01-01",
    #         dates < "2020-01-01"
    #     ],
    #     [0, 1],
    #     default=2
    # )

    # mu_params = np.array([mu1, mu2, mu3])

    # sigma_e_params = np.array([
    #     sigma_e1,
    #     sigma_e2,
    #     sigma_e3
    # ])

    # mu_t = mu_params[regime]
    # sigma_e_t = sigma_e_params[regime]

    # Inflation (centered or not around its long-run level)
    Xt = pi[:-1] - mu
    # Xt = pi[:-1] - mu_t[:-1] # Déterministe

    # Reduced-form dependent variable:
    Yt = (pi[1:] - mu) 
    # Yt = pi[1:] - mu_t[1:] # Déterministe

    T = len(Yt)

    # ---------------------------------------------------------
    # State-space matrices
    # ---------------------------------------------------------
    N = q + 2    
    
    # Diffuse initialisation for persistence parameter    
    N = q + 2

    # Transition matrix (N, N)
    Tmat = np.zeros((N, N))
    Tmat[0, 0] = 1.0
    Tmat[2:, 1:-1] = np.eye(q)

    # Innovation loading matrix (N, 2)
    R = np.zeros((N, 2))
    R[0, 0] = 1.0
    R[1, 1] = 1.0

    RQR = R @ Q @ R.T
    
    # ---------------------------------------------------------
    # Storage variables
    # ---------------------------------------------------------
    Stf = np.zeros((T, N))
    St = np.zeros((T, N))
    Rhot = np.zeros(T)

    Ytf = np.zeros(T)
    Pit = np.zeros(T)
    Pitt = np.zeros(T)
    Err = np.zeros(T)

    PtS = np.zeros((T, N, N))
    PtY = np.zeros(T)
    Pt = np.zeros((T, N, N))
    
    Kt = np.zeros((T, N))
    Lt = np.zeros(T)

    # =========================================================
    # Kalman filter
    # =========================================================
    # 1. Initialisation
    
    # Esperance of the state
    SForecast = np.zeros(N)
    SForecast[0] = rho_bar
    
    # Variance of state
    PForecast = np.diag(
        [u] + [e] * (N - 1)
    )

    I = np.eye(N)
    
    for t in range(T):
        
        # # Current observation corresponds to pi[t+1] # Déterministe
        # Qt = np.diag([
        #     sigma_u**2,
        #     sigma_e_t[t+1]**2
        # ])
        
        # RQR = R @ Qt @ R.T
        
        if t == 0:
            Stf[t] = SForecast
            PtS[t] = PForecast
        else:
            # 2. Forecast the states (St)
            Stf[t] = Tmat @ St[t-1]
            PtS[t] = (
                Tmat @ Pt[t-1] @ Tmat.T + RQR
            )
        
        # 2. Observation vector
        Zt = np.concatenate((
            [Xt[t], 1.0], F
        ))
        
        # 3. Observation prediction
        Ytf[t] = Zt @ Stf[t]
        
        # 4. Forecast error and variance
        Err[t] = Yt[t] - Ytf[t]
        PtY[t] = Zt @ PtS[t] @ Zt
        
        if PtY[t] <= 0 or not np.isfinite(PtY[t]):
            if return_loglik:
                return np.inf
            raise ValueError("Invalid forecast variance")
        
        # 5. Kalman gain
        Kt[t] = (PtS[t] @ Zt) / PtY[t]

        # 6. State update
        St[t] = Stf[t] + Kt[t] * Err[t]

        # Joseph covariance update
        A = I - np.outer(Kt[t], Zt)
        Pt[t] = (
            A @ PtS[t] @ A.T
        )

        # Numerical symmetry
        Pt[t] = 0.5 * (Pt[t] + Pt[t].T)

        # 7. Inflation estimates
        Pit[t] = Ytf[t] + mu
        Pitt[t] = Zt @ St[t] + mu

        # 8. Filtered persistence
        Rhot[t] = St[t, 0]

        # 7. Log-likelihood
        # =====================================================
        Lt[t] = -0.5 * (
            np.log(2 * np.pi)
            + np.log(PtY[t])
            + Err[t]**2 / PtY[t]
        )

    # =========================================================
    # Results...
    # =========================================================
    results = {
        "Y": pi[1:],
        "FittedY": Pitt,
        "ForecastY": Pit,
        "Err": Err,
        "forecastVarState": PtS,
        "filteredVarState": Pt,
        "forecastVarY": PtY,
        "forecastState":Stf,
        "filteredState": St,
        "Rho": Rhot,
        "KalmanGain": Kt,
        "LogLikelihood": Lt
        }
    
    neg_loglik = -np.nansum(Lt)

    if return_loglik:
        return neg_loglik

    return results

def kalman_smoother(results, parameters, cMu=True, cRho=True):
    # Get parameters
    mu, rho_bar, F, Q, e, u, q = get_parameters(
        parameters,
        cMu=cMu,
        cRho=cRho
    )
    
    # Filter outputs
    Stf = results["forecastState"]
    St = results["filteredState"]
    PtS = results["forecastVarState"]
    Pt = results["filteredVarState"]

    n_obs, N = St.shape

    # Transition matrix
    Tmat = np.zeros((N, N))
    Tmat[0, 0] = 1.0
    Tmat[2:, 1:-1] = np.eye(q)

    # Storage
    StSmoothed = np.zeros_like(St)
    PtSmoothed = np.zeros_like(Pt)

    # Terminal conditions
    StSmoothed[-1] = St[-1]
    PtSmoothed[-1] = Pt[-1]

    # Backward recursion
    for t in range(n_obs - 2, -1, -1):

        # RTS smoothing gain:
        # J = Pt[t] @ Tmat.T @ inv(PtS[t+1])
        A = Pt[t] @ Tmat.T

        J = solve(
            PtS[t+1],
            A.T,
            assume_a="sym"
        ).T

        # Smoothed state
        StSmoothed[t] = (
            St[t]
            + J @ (StSmoothed[t+1] - Stf[t+1])
        )

        # Smoothed covariance
        PtSmoothed[t] = (
            Pt[t]
            + J @ (PtSmoothed[t+1] - PtS[t+1]) @ J.T
        )

        # Numerical symmetry
        PtSmoothed[t] = 0.5 * (
            PtSmoothed[t] + PtSmoothed[t].T
        )

    return {
        "smoothedState": StSmoothed,
        "smoothedVarState": PtSmoothed,
        "smoothedRho": StSmoothed[:, 0],
        "smoothedVarRho": PtSmoothed[:, 0, 0]
    }

def objective(X0, pi, cRho=True, cMu=True):

    nll = kalman_filter_inflation(
        X0, pi, cRho, cMu,
        return_loglik=True
    )

    return nll if np.isfinite(nll) else 1e12

def objective_scaled(x, pi, scale, cRho=True, cMu=True):

    # Recover original parameter units
    params = x * scale

    return objective(params, pi, cRho, cMu)

def persistence_constraint(
    X0, pi, cRho=True, cMu=True, rho_max=0.999
):
    results = kalman_filter_inflation(
        X0, pi, cRho, cMu,
        return_loglik=False
    )

    rho_filtered = np.asarray(results["Rho"])
    rho_forecast = np.asarray(results["forecastState"][:, 0])

    rho_all = np.concatenate([
        rho_filtered,
        rho_forecast
    ])

    # Constraints >= 0
    return np.concatenate([
        rho_max - rho_all,
        rho_max + rho_all
    ])


# Optimise -LogLikelihood (scaled parameters for numerical stability)
def optNegLogLike(
    X0,
    pi,
    cMu=True,
    cRho=True,
    rho_max=0.99
):
    
    q = len(X0) - int(cMu) - int(cRho) - 2

    bounds = []
    scale = []
    
    if cMu:
        bounds.append((None, None))
        scale.append(0.001)
        
    if cRho:
        bounds.append((-rho_max, rho_max))
        scale.append(1)


    bounds += [(-0.99, 0.99)] * q
    scale += [(1)] * q

    bounds += [
        (0, None),
        (0, None)
    ]
    scale += [
        (0.001),              # Sigma Epsilon
        (0.1)                 # Sigma U
    ]

    # Scaled starting values
    x0_scaled = X0 / scale

    # Scaled bounds
    bounds_scaled = [
        (
            None if lb is None else lb / s,
            None if ub is None else ub / s
        )
        for (lb, ub), s in zip(bounds, scale)
    ]
    
    # constraints = [
    #     {
    #         "type": "ineq",
    #         "fun": persistence_constraint,
    #         "args": (pi, cRho, cMu, rho_max)
    #     }
    # ]
    
    # Optimisation in scaled coordinates
    res_scaled = minimize(
        objective_scaled,
        x0=x0_scaled,
        args=(pi, scale, cRho, cMu),
        bounds=bounds_scaled,
        method="L-BFGS-B",
        jac="3-point",
        options={
            "ftol": 1e-15,
            "gtol": 1e-6,
            "maxiter": 10000,
            "maxfun": 100000,
            "maxls": 50,
            "maxcor": 20
        }
    )
    
    # res = minimize(
    #     objective,
    #     X0,
    #     args=(pi, cRho, cMu),
    #     # method="SLSQP",
    #     method="L-BFGS-B",
    #     bounds=bounds,
    #     # constraints=constraints,
    #     options={
    #         "ftol": 1e-15,
    #         "gtol": 1e-6,
    #         "maxiter": 10000,
    #         "maxfun": 100000,
    #         "maxls": 50,
    #         "maxcor": 20
    #     }
    # )
    
    # Recover original parameter units
    scale = np.asarray(scale, dtype=float)
    S = np.diag(scale)

    res_scaled.x = res_scaled.x * scale

    res_scaled.jac = res_scaled.jac / scale

    res_scaled.hess_inv = (
        S @ np.asarray(res_scaled.hess_inv.todense()) @ S.T
    )

    return res_scaled