from fismi.io import load_input, load_config
import numpy as np
import pandas as pd
from fismi.models import kalAlgoArma
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from scipy.stats import norm
from fismi.maths import rmse, rolling_largest_ar_root, adfSummary, residualDiagnostics
from scipy.optimize import minimize
import statsmodels.api as sm 
import statistics as stat
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller

from itertools import product
import warnings

########################################################
# Settings
# Select country
country = "JP"
cMu = True
cRho = True

print(f"\n--- {country} ---")
config = load_config(country)
startDate = config["persistence"]["startDate"]
target = config["persistence"]["target"].upper()
qLag = config["persistence"]["q_lag"]
_, _, prices = load_input(country)

# Glissement annuel
inflationGa = np.log(
    prices[target].dropna()
).diff(
    12
).dropna()

# Mensuel
inflation = np.log(
    prices[target].dropna()
).diff(
    1
).dropna().reindex(inflationGa.index)

# Dates
dates = inflationGa.index

########################################################
# Multi start
rng = np.random.default_rng(42) # Seed
inflation = inflation.to_numpy()

runs = []

for i in range(100):
    x0 = np.array([
    rng.uniform(-0.01, 0.01),                  # mu
    rng.uniform(-0.99, 0.99),                  # rho_bar
    *rng.uniform(-0.99, 0.99, size=qLag),      # phi_1, ..., phi_qLag
    rng.uniform(1e-6, 0.5),                    # D
    rng.uniform(1e-6, 0.5),                    # B
    ])

    try:
        res = kalAlgoArma.optNegLogLike(
            x0,
            inflation,
            cMu=cMu,
            cRho=cRho
        )

        nll = kalAlgoArma.kalman_filter_inflation(
            res.x,
            inflation,
            cMu=cMu,
            cRho=cRho,
            return_loglik=True
        )
        
        mu, rho_bar, *phi, D, B = res.x

        runs.append({
            "run": i,
            "success": res.success,
            "message": res.message,
            "objective": res.fun,
            "loglik": -res.fun,
            "mu": mu,
            "rho_bar": rho_bar,
            **{f"phi_{j}": value for j, value in enumerate(phi, start=1)},
            "D": D,
            "B": B,
            "lambda": (D / B) ** 2,
        })

    except (ValueError, FloatingPointError, OverflowError):
        continue

dfMultiStart = pd.DataFrame(runs)

dfMultiStart = dfMultiStart.sort_values(
    "objective"
).reset_index(drop=True)

########################################################
# Do several different initial parameters lead to the same NLL ?
successful = dfMultiStart.loc[(dfMultiStart["success"]==True)]

# Plot the distribution of each parameter
params = ["mu", "rho_bar", *[f"phi_{j}" for j in range(1, qLag + 1)], "D", "B", "lambda"]

# Best solution according to the objective function
best = successful.loc[successful["objective"].idxmin()]

fig, axes = plt.subplots(
    2, 3,
    figsize=(16, 8),
    constrained_layout=True
)

for ax, c in zip(axes.flat, params):

    values = successful[c].dropna()

    ax.hist(
        values,
        bins=30,
        color="skyblue",
        edgecolor="black",
        alpha=0.7
    )

    ax.axvline(
        best[c],
        color="darkred",
        linestyle="--",
        linewidth=1.5,
        label="Best optimum"
    )

    ax.set_title(c.upper(), fontsize=13)
    ax.set_xlabel("Estimated value")
    ax.set_ylabel("Frequency")
    ax.legend()

plt.show()


# Plot some of the successful results...
x0 = successful[params].iloc[0].values

df = kalAlgoArma.kalman_filter_inflation(
    x0,
    inflation,
    cMu=cMu,
    cRho=cRho,
    return_loglik=False
)
T = len(df["Y"])
dateStr = dates[-T:]

# 1. Observed vs fitted inflation
rMse = rmse(df["Y"], df["FittedY"])
fig, ax = plt.subplots(figsize=(16, 5))

ax.plot(dateStr, df["Y"] * 100,
        color="darkgrey", label="Observed inflation")
ax.plot(dateStr, df["ForecastY"] * 100,
        color="darkblue", label=f"Fitted inflation ({rMse*100:.2f} pp)")

ax.set_ylabel("Inflation (%)")
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.show()


# 2. Time-varying persistence and confidence interval
fig, ax = plt.subplots(figsize=(16, 5))
alpha=0.90
z = norm.ppf(alpha)  # 90% bilateral confidence interval

RhoFiltered = df["Rho"]
std = np.sqrt(df["forecastVarState"][:,0,0])

df["RhoLower90"] = (RhoFiltered) - z * std
df["RhoUpper90"] = (RhoFiltered) + z * std

ax.fill_between(
    dateStr,
    df["RhoLower90"],
    df["RhoUpper90"],
    color="grey",
    alpha=0.20,
    linewidth=0,
    label=f"{alpha*100:.0f}% confidence interval"
)

ax.plot(dateStr, RhoFiltered,
        color="orange",
        label=r"Filtered $\rho_t$")

ax.axhline(x0[1], color="red", linestyle="--", linewidth=1)

ax.set_ylabel(r"Persistence ($\rho_t$)")
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.show()


# Probability that persistence exceeds its long-run mean
rhoBar = x0[1]
z = (df["Rho"] - 1) / np.sqrt(df["filteredVarState"][:,0,0])
probHighPersistence = norm.cdf(z)
df["probHighPersistence"] = probHighPersistence

fig, axes = plt.subplots(
    2, 1, figsize=(14, 7), sharex=True
)

# Filtered persistence
axes[0].plot(
    dateStr, df["Rho"],
    color="darkblue", label="Filtered persistence"
)

axes[0].axhline(
    rhoBar, color="black", linestyle="--",
    label="Long-run persistence"
)

axes[0].set_ylabel("Persistence")
axes[0].legend()
axes[0].grid(alpha=0.2)

# Probability
axes[1].plot(
    dateStr, df["probHighPersistence"],
    color="darkorange",
    label=r"$P(\hat \rho_{t|t} > 1)$"
)

axes[1].axhline(0.90, color="red", linestyle="--")
axes[1].axhline(0.10, color="green", linestyle="--")
axes[1].axhline(0.50, color="grey", linestyle=":")

axes[1].set_ylim(0, 1)
axes[1].set_ylabel("Probability")
axes[1].legend()
axes[1].grid(alpha=0.2)

plt.tight_layout()
plt.show()


# Plot with ISMI...
dfIsmi = pd.read_parquet(f"/Users/lea_gosselin/GitRepo/ismi-index/results/{country}Ismi.parquet")
df["ISMI"] = dfIsmi["ISMI"].reindex(dateStr)

df["InflationRegime"] = np.select(
    [
        (df["ISMI"] > 0) & (df["probHighPersistence"] >= 0.90),
        (df["ISMI"] > 0) & (df["probHighPersistence"] <= 0.10),
        (df["ISMI"] < 0) & (df["probHighPersistence"] >= 0.90),
        (df["ISMI"] < 0) & (df["probHighPersistence"] <= 0.10)
    ],
    [
        "Persistent inflationary pressures",
        "Transitory inflationary pressures",
        "Persistent disinflationary pressures",
        "Transitory disinflationary pressures"
    ],
    default="Uncertain"
)



# Constante... Time-varying...
cFiltered = x0[0]*(1-RhoFiltered)

fig, ax = plt.subplots(
    figsize=(16, 8)
)
ax.plot(dateStr, df["Y"] * 100,
            color="darkgrey", label="Monthly inflation")
ax.plot(dateStr, cFiltered * 100,
            color="orange", label=r"Filtered time-varying constant $c_{t|t-1} = \mu (1-\rho_{t|t-1})$")

ax.legend()
ax.grid(alpha=0.3)


# Etude des erreurs...
errors = df["Err"]

print("Mean innovation:", np.mean(errors))
print("Innovation std:", np.std(errors))
print("RMSE forecast:", rmse(df["Y"], df["ForecastY"]))

fig, ax = plt.subplots(figsize=(16, 4))

ax.plot(dateStr, errors * 100, color="darkblue")
ax.axhline(0, color="black", linestyle="--")
ax.axhline(np.mean(errors) * 100,
           color="red", linestyle=":",
           label="Mean innovation")

ax.set_ylabel("Forecast error (pp)")
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.show()


# Standardized one-step-ahead Kalman innovations
z = (
    np.asarray(df["Err"])
    / np.sqrt(np.asarray(df["forecastVarY"][:,0,0]))
)

# ACF and PACF
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

plot_acf(z, lags=36, ax=axes[0])
axes[0].set_title("Standardized KF Innovations (ACF)")

plot_pacf(z, lags=36, ax=axes[1], method="ywm")
axes[1].set_title("Standardized KF Innovations (PACF)")

axes[0].grid(alpha=0.3)
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.show()



### NLL et delta NLL
valid = successful.sort_values("objective")
valid = valid[valid["objective"] < 0]
valid["delta_nll"] = valid["objective"] - best["objective"]
print("Descriptive statistics of valid NLL")
print(valid["delta_nll"].describe())

for threshold in [1e-4, 1e-2, 0.1, 1, 5]: # How many of the K draws lead to almost identical (up to a threshold) NLL ?
    n = (valid["delta_nll"] <= threshold).sum()
    print(f"Delta NLL <= {threshold} (threshold) : {n}/{len(valid)} identical likelihood")

# Plot the likelihood profile
fig, ax = plt.subplots(figsize=(10, 5))

ax.scatter(
    np.arange(len(valid)),
    valid["delta_nll"],
    s=12,
    alpha=0.7
)

ax.set_yscale("symlog", linthresh=1e-4)
ax.set_ylabel("Difference from best NLL")
ax.set_xlabel("Ranked optimization runs")
ax.grid(alpha=0.3)

plt.show()

### Do best solutions converge to the same parameters ?
# For several different value, some of the NLL obtained are identical. Do they lead to the same optimal parameters ?
near = valid.loc[
    valid["delta_nll"] <= 0.01
].copy()

print("\nDispersion among best solutions:")
print(
    near[params].agg(["min", "max", "std"]).T
)




# Test profilé
param_names = [
    "mu",
    "rho_bar",
    *[f"phi_{j}" for j in range(1, qLag + 1)],
    "D",
    "B",
]

bounds = [
    (-0.01, 0.01),                # mu
    (-0.99, 0.99),                # rho_bar
    *([(-0.99, 0.99)] * qLag),    # phi_1, ..., phi_qLag
    (1e-3, 0.5),                  # D
    (1e-2, 0.5),                  # B
]

N = len(param_names)
K = 40

# Meilleure solution admissible du multistart
best = valid.loc[valid["objective"].idxmin()]
theta_hat = best[param_names].to_numpy(dtype=float)


def nll(theta):
    # Cette fonction doit renvoyer la NÉGATIVE log-vraisemblance.
    return kalAlgoArma.kalman_filter_inflation(
        theta, inflation,
        cMu=True, cRho=True,
        return_loglik=True,
    )


def profile_parameter(j, grid, theta_hat):
    other = np.arange(N) != j
    bounds_other = [bound for k, bound in enumerate(bounds) if k != j]
    rows = []

    for value in grid:
        # Seul theta[j] reste fixé pendant la minimisation.
        theta = theta_hat.copy()
        theta[j] = value

        def objective_profile(x):
            theta[other] = x
            return nll(theta)

        res = minimize(
            objective_profile,
            x0=theta_hat[other],
            method="L-BFGS-B",
            bounds=bounds_other,
        )

        rows.append({
            "value": value,
            "nll": res.fun,
            "success": res.success,
            "message": res.message,
        })

    return pd.DataFrame(rows)


# Deux graphiques par ligne, quel que soit qLag
ncols = 2
nrows = (N + ncols - 1) // ncols
fig, axes = plt.subplots(
    nrows, ncols, figsize=(14, 3.8 * nrows), squeeze=False
)

profile = {}
nll_hat = nll(theta_hat)

for j, name in enumerate(param_names):
    lower, upper = bounds[j]

    # D et B sont positifs et peuvent être proches de zéro.
    if name in ("D", "B"):
        grid = np.geomspace(lower, upper, K)
    else:
        grid = np.linspace(lower, upper, K)

    # Inclut exactement le MLE, même s'il tombe entre deux points.
    grid = np.unique(np.append(grid, theta_hat[j]))

    df = profile_parameter(j, grid, theta_hat)
    df["delta_nll"] = df["nll"] - nll_hat
    profile[name] = df

    ax = axes.flat[j]
    ax.plot(df["value"], df["delta_nll"].where(df["success"]))
    ax.axvline(theta_hat[j], color="red", linestyle="--", label="MLE")
    ax.axhline(0, color="grey", linewidth=0.8)

    if name in ("D", "B"):
        ax.set_xscale("log")

    ax.set_title(name)
    ax.set_xlabel("Valeur du paramètre fixé")
    ax.set_ylabel("NLL profilée − NLL du MLE")
    ax.grid(alpha=0.3)
    ax.legend()

for ax in list(axes.flat)[N:]:
    ax.set_visible(False)

plt.tight_layout()
plt.show()