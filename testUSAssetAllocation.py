from fismi.io import load_input, save_persistence, load_config
from fismi.models import estimate_persistence
from matplotlib.colors import ListedColormap, BoundaryNorm
from fismi.maths import rmse, localProjections, rollingLocalProjections
from fismi.allocation import xStar, xStarOpt
import matplotlib.pyplot as plt
import yfinance as yf
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from matplotlib.ticker import AutoMinorLocator
from fismi.maths import residual_diagnostics, plot_residual_diagnostics
import pandas as pd
from dateutil.relativedelta import relativedelta
import numpy as np
import matplotlib.dates as mdates
from scipy.stats import norm
import statsmodels.formula.api as smf
from statsmodels.iolib.summary2 import summary_col
import statsmodels.api as sm 
import os
from datetime import datetime
import matplotlib.dates as mdates
from matplotlib.patches import Patch
from fismi.data import query
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.arima.model import ARIMA
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import matplotlib.dates as mdates

# Path
ROOT = Path(__file__).resolve().parents[0]

for country in ["US"]:
    config = load_config(country)
    params = config["data"] 
    target = config["persistence"]["target"].upper()
    startDate = config["persistence"]["startDate"]
    p = config["persistence"]["p_lag"]
    q = config["persistence"]["q_lag"]
    inf_lag = config["persistence"]["inflation_lag"]
    model_name = config['persistence']['model']
    folder = "results"
    
    print(f"\n--- {country} ---")
    headPrices, _, prices = load_input(country)

    pi = np.log(prices.loc[prices.index >= startDate, target]).diff(inf_lag).dropna()
    headlineY = np.log(headPrices.loc[headPrices.index >= startDate, "HEADLINE"]).diff(12).dropna()
    headlineM = np.log(headPrices.loc[headPrices.index >= startDate, "HEADLINE"]).diff(1).dropna()

    # Load results
    df = pd.read_parquet(ROOT / folder / f"{country}Persistence.parquet")
    estParams = pd.read_json(ROOT / folder / f"{country}Persistence.json")["parameters"]
    ismiDf = pd.read_parquet(ROOT / folder / f"{country}Ismi.parquet")
    ismi = ismiDf.loc[startDate:, "ISMI"]
    
    # ============================================================
    # 0. PREPARE DATA
    # ============================================================

    # Actual inflation (log differences, in %)
    headline = prices[target].sort_index()
    mom = np.log(headline).diff(1)
    yoy = np.log(headline).diff(12)

    # Align with Kalman estimation dates
    dates = df.index
    mom = mom.reindex(dates)
    yoy = yoy.reindex(dates)
    
    # RMSE MoM
    forecastInflation = df['ForecastInflation'].values
    rmseMoM = rmse(mom.values, forecastInflation)


    # ============================================================
    # 2. PERSISTENCE
    # ============================================================
    rhoFiltered = df["RhoFiltered"]
    rhoSmoothed = df["RhoSmoothed"]

    # 90% interval for smoothed persistence
    z90 = norm.ppf(0.95) # Oui, vraie valeur 1.64

    varRho = np.asarray(
        df['VarStateSmoothed']
    )
    stdRho = np.sqrt(
        np.maximum(varRho, 0)
    )

    rhoLower = rhoSmoothed - z90 * stdRho
    rhoUpper = rhoSmoothed + z90 * stdRho

    # Projections locales
    coefs, IC10, IC90, SDPlus, SDMinus = localProjections(
        pi, # Monthly Core or Headline inflation
        p=12,
        h=np.arange(13)
    )

    IRF = coefs["Inflation"]
    IRF1 = IRF.loc[1]
    IRF12 = IRF.loc[12]
    CumIRF12 = IRF.loc[1:12].sum()
    
    # Rolling IRF
    LP = rollingLocalProjections(pi)
    correl = pi.rolling(60).corr(pi.shift(1))

    # Utiliser ici la même transformation (YoY ou MoM) que pour le TVP-ARMA
    irf1 = (rhoFiltered + estParams[2]).rename("IRF1")
    fig, ax = plt.subplots(figsize=(16, 5))
    line_infla, = ax.plot(
        yoy,
        color="firebrick", lw=1.5, 
        label=f"Year-on-year {target} inflation"
    )
    
    axBis = ax.twinx()

    line_ismi, = axBis.plot(
        ismi.index, ismi, linestyle="dotted",
        color="black", lw=2, label="ISMI (net)"
    )
    
    line_irf, = axBis.plot(
        irf1.loc[startDate:],
        color="darkblue", lw=1.5, label="TVP-ARMA — IRF(1)"
    )
    
    line_corr, = axBis.plot(
        correl,
        color="dimgray", lw=1.5, linestyle="--",
        label="60-month rolling autocorrelation"
    )

    axBis.axhline(0, color="black", lw=0.8)
    
    axBis.axhline(irf1.mean(), color="red", linestyle="--", lw=0.8)

    ax.set(
        title="Inflation shock momentum and short-term persistence",
        ylabel="ISMI (percentage points)",
    )
    axBis.set_ylabel("IRF(1) / autocorrelation")

    ax.legend(handles=[line_infla, line_ismi, line_irf, line_corr], frameon=False)
    ax.grid(alpha=0.2)

    plt.tight_layout()
    plt.show()
    
    
    # Corrélation entre les mesures

    metrics = pd.concat(
        [   
            headlineY.rename("Head. YoY"),
            headlineM.rename("Head. MoM"),
            yoy.rename(f"{target} YoY"),
            mom.rename(f"{target} MoM"),
            ismi.rename("ISMI"),
            irf1.rename("TVP-ARMA IRF(1)"),
            correl.rename("Rolling ACF(1)"),
            LP["IRF1"].rename("LP IRF(1)")
        ],
        axis=1,
    ).sort_index().loc[startDate:].dropna()

    corr_matrix = metrics.corr(method="pearson")
    print(f"{len(metrics)} mois communs")
    print(corr_matrix.round(3))
    
# ============================================================
# CORRELATION TABLE — LATEX EXPORT
# ============================================================
    corr = corr_matrix.copy()

    # Lower triangular matrix
    mask = np.triu(
        np.ones(corr.shape, dtype=bool),
        k=1
    )

    corr = corr.mask(mask)

    # Numbered variables
    corr.index = [
        f"({i+1}) {name}"
        for i, name in enumerate(corr.index)
    ]

    corr.columns = [
        f"({i+1})"
        for i in range(len(corr.columns))
    ]

    # Export to LaTeX
    latex = corr.to_latex(
        float_format="%.3f",
        na_rep="",
        escape=False,
        column_format="l" + "c" * len(corr.columns)
    )

    # Save
    with open(
        f"{country}_CorrelationMatrix.tex",
        "w",
        encoding="utf-8"
    ) as f:
        f.write(latex)



# Horse race (In-Sample)
threshold = 0.10    # Persistence threshold

data = metrics.copy()
data["MoM"] = data["CORE MoM"] * 100
data["YoY"] = data["CORE YoY"] * 100
data["IRF"] = data["TVP-ARMA IRF(1)"]
data["Interaction"] = data["ISMI"] * data["IRF"]
data["HighInflation"] = (data["YoY"] > 3).astype(int)
data["Positive"] = (data["ISMI"] > 0).astype(int)
data["Persistent"] = (data["IRF"] >= threshold).astype(int)
data["RegimeInteraction"] = (
    data["Positive"] * data["Persistent"]
)

# For OLS
dataOls = data.copy()
dataOls["Y"] = dataOls["MoM"].shift(-1) # Observed

# Echantillon commun à toutes les spécifications
dataOls = dataOls.dropna()

# Spécifications
formulas = [
    "Y ~ MoM",
    "Y ~ MoM + YoY",
    "Y ~ MoM + YoY + ISMI",
    "Y ~ MoM + YoY + IRF",
    "Y ~ MoM + YoY + ISMI + IRF",
    "Y ~ MoM + YoY + Interaction",
    "Y ~ MoM + YoY + ISMI + IRF + Interaction"
]

models = [
    smf.ols(formula, data=dataOls).fit(
        cov_type="HAC",
        cov_kwds={"maxlags": 12}
    )
    for formula in formulas
]

table = summary_col(
    models,
    stars=True,
    float_format="%.3f",
    model_names=[f"({i+1})" for i in range(len(models))],
    regressor_order=[
        "Intercept", "MoM", "YoY", "ISMI", "IRF", "Interaction"
    ],
    info_dict={
        "Observations": lambda x: f"{int(x.nobs)}",
        "AIC": lambda x: f"{x.aic:.2f}",
        "BIC": lambda x: f"{x.bic:.2f}",
        "RMSE (pp)": lambda x: f"{np.sqrt(np.mean(x.resid**2)):.3f}"
    }
)

print(table)

# Horse race (in-sample forecast) pi_{t+h} regressé sur ismi_t * irf_t, mom_{t-1}, yoy_{t-1} 
horizons = [1, 3, 6, 12]

for h in horizons:
    dataOls[f"Y_{h}"] = dataOls["MoM"].shift(-h)

sample = dataOls.dropna().copy()

modelsH = [
    smf.ols(
        f"Y_{h} ~ MoM + YoY + Interaction",
        data=sample
    ).fit(
        cov_type="HAC",
        cov_kwds={"maxlags": 12}
    )
    for h in horizons
]

tableH = summary_col(
    modelsH,
    stars=True,
    float_format="%.3f",
    model_names=[f"h = {h}" for h in horizons],
    regressor_order=["Intercept", "MoM", "YoY", "Interaction"],
    info_dict={
        "Observations": lambda x: f"{int(x.nobs)}",
        "AIC": lambda x: f"{x.aic:.2f}",
        "BIC": lambda x: f"{x.bic:.2f}",
        "RMSE (pp)": lambda x: f"{np.sqrt(np.mean(x.resid**2)):.3f}"
    }
)

print(tableH)


# Si l'on suppose qu'on a des régimes déterminés
# ============================================================
# 1. REGIME IDENTIFICATION
# ============================================================

regime_order = [
    "Disinflation - Transitory",
    "Disinflation - Persistent",
    "Inflation - Transitory",
    "Inflation - Persistent"
]

data["Regime"] = np.select(
    [
        (data["ISMI"] <= 0) & (data["IRF"] < threshold),
        (data["ISMI"] <= 0) & (data["IRF"] >= threshold),
        (data["ISMI"] > 0) & (data["IRF"] < threshold),
        (data["ISMI"] > 0) & (data["IRF"] >= threshold)
    ],
    regime_order,
    default=None
)

# ============================================================
# 2. FORWARD INFLATION DYNAMICS
# ============================================================

for h in [1, 3, 6]:

    # Future monthly inflation
    data[f"MoM forward {h}m"] = data["MoM"].shift(-h)

    # Future cumulative inflation
    data[f"Cumul {h}m"] = (
        data["MoM"].rolling(h).sum().shift(-h)
    )

    # Future annual inflation
    data[f"YoY forward {h}m"] = data["YoY"].shift(-h)

    # Change in annual inflation (or, increase in the price level over the period)
    data[f"Delta YoY {h}m"] = (
        data["YoY"].shift(-h) - data["YoY"]
    )

    # Probability of inflation acceleration
    delta = data[f"Delta YoY {h}m"]

    data[f"Acceleration {h}m"] = (
        delta.gt(0).astype(float).where(delta.notna())
    )

# ============================================================
# 3. CONTEMPORANEOUS STATISTICS
# ============================================================

g = data.groupby("Regime")

stats = g.agg(
    N=("MoM", "count"),
    MoM_Mean=("MoM", "mean"),
    MoM_Median=("MoM", "median"),
    MoM_SD=("MoM", "std"),
    YoY_Mean=("YoY", "mean"),
    YoY_Median=("YoY", "median"),
    YoY_SD=("YoY", "std"),
    ISMI_Mean=("ISMI", "mean"),
    IRF_Mean=("IRF", "mean")
)

stats.insert(
    1, "Frequency (%)",
    100 * stats["N"] / stats["N"].sum()
)

# ============================================================
# 4. FORWARD STATISTICS
# ============================================================

for h in [1, 3, 6]:

    stats[f"Cumul {h}m"] = (
        g[f"Cumul {h}m"].mean()
    )

    stats[f"YoY forward {h}m"] = (
        g[f"YoY forward {h}m"].mean()
    )

    stats[f"Delta YoY {h}m"] = (
        g[f"Delta YoY {h}m"].mean()
    )

    stats[f"P(Acceleration {h}m) (%)"] = (
        100 * g[f"Acceleration {h}m"].mean()
    )

    stats[f"N forward {h}m"] = (
        g[f"Cumul {h}m"].count()
    )

# Identify consecutive episodes (duration of episodes)
data["Episode"] = (
    data["Regime"].ne(data["Regime"].shift())
).cumsum()

episodes = (
    data.dropna(subset=["Regime"])
    .groupby(["Regime", "Episode"])
    .size()
    .rename("Duration")
    .reset_index()
)

duration = episodes.groupby("Regime")["Duration"].agg(
    ["count", "mean", "median", "max"]
)

stats["Number of episodes"] = duration["count"]
stats["Mean duration (months)"] = duration["mean"]
stats["Median duration (months)"] = duration["median"]
stats["Max duration (months)"] = duration["max"]

# Empirical regime transition matrix
transition = pd.crosstab(
    data["Regime"],
    data["Regime"].shift(-1),
    normalize="index"
).reindex(
    index=regime_order,
    columns=regime_order
) * 100

print("")
print("Empirical transition matrix")
print("")
print(transition.round(2))

stats["P(Staying in regime) (%)"] = pd.Series(
    np.diag(transition),
    index=transition.index
)

# Descriptive statistics
print("")
print("Descriptive statistics per regime")
print("")

stats = stats.reindex(regime_order)
print(stats.T.round(3))

# Graphique
# On garde l’échantillon utile
plot_df = data[["Head. YoY", "YoY", "Regime"]].dropna().copy()

# ============================================================
# 3. COLORS
# ============================================================

regime_colors = {
    "Disinflation - Transitory": "#A9BBD5",   # bleu gris clair
    "Disinflation - Persistent": "#2F6AA6",   # bleu gris plus soutenu
    "Inflation - Transitory": "#E3AA60",      # beige / sable
    "Inflation - Persistent": "#C3552A",      # brun orangé
}

# ============================================================
# 4. FIND CONTIGUOUS REGIME EPISODES
# ============================================================

plot_df["RegimeBlock"] = (
    plot_df["Regime"] != plot_df["Regime"].shift(1)
).cumsum()

episodes = (
    plot_df.reset_index()
    .groupby("RegimeBlock")
    .agg(
        start=(plot_df.reset_index().columns[0], "first"),
        end=(plot_df.reset_index().columns[0], "last"),
        regime=("Regime", "first")
    )
)

# ============================================================
# 5. PLOT
# ============================================================
fig, (ax, ax_regime) = plt.subplots(
    2, 1,
    figsize=(14, 5),
    sharex=True,
    gridspec_kw={
        "height_ratios": [18, 0.7],
        "hspace": 0.03
    }
)

# ============================================================
# PANEL A — INFLATION
# ============================================================

ax.plot(
    plot_df.index,
    plot_df["Head. YoY"]*100,
    color="black",
    lw=1.5,
    label="Headline PCE"
)

ax.plot(
    plot_df.index,
    plot_df["YoY"],
    color="#666666",
    lw=1.5,
    linestyle="--",
    label="Core PCE"
)

ax.set_title(
    "US inflation and identified inflation regimes",
    fontsize=12
)

ax.set_ylabel("Inflation (YoY, %)")

ax.grid(axis="x", color="#D0D0D0", linewidth=0.7)
ax.grid(axis="y", color="#E6E6E6", linewidth=0.5)
ax.set_axisbelow(True)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.legend(
    loc="upper left",
    frameon=False,
    fontsize=10
)

ax.tick_params(axis="x", bottom=False)

# ============================================================
# PANEL B — INFLATION REGIMES
# ============================================================

for date, regime in plot_df["Regime"].dropna().items():

    start = date.to_period("M").start_time
    end = (date.to_period("M") + 1).start_time

    ax_regime.axvspan(
        start,
        end,
        color=regime_colors[regime],
        alpha=0.85,
        linewidth=0
    )

ax_regime.set_yticks([])
ax_regime.set_ylim(0, 1)

for spine in ax_regime.spines.values():
    spine.set_visible(False)

ax_regime.xaxis.set_major_locator(mdates.YearLocator(4))
ax_regime.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

ax_regime.set_xlim(
    plot_df.index.min(),
    plot_df.index.max()
)

# ============================================================
# REGIME LEGEND
# ============================================================

regime_handles = [
    Patch(
        facecolor=regime_colors[name],
        edgecolor="none",
        alpha=0.85,
        label=name
    )
    for name in regime_order
]

ax_regime.legend(
    handles=regime_handles,
    loc="upper center",
    bbox_to_anchor=(0.5, -1.5),
    ncol=4,
    frameon=False,
    fontsize=9
)

fig.subplots_adjust(bottom=0.15)

plt.savefig(
    "US_Inflation_Regimes.pdf",
    bbox_inches="tight"
)

plt.show()

# ============================================================
# INFLATION COMPASS — DYNAMIC PORTFOLIO OPTIMISATION
# ============================================================
# Actif sans risque
SAFE = "BIL"

assets = [
    "^SP500TR", # S&P 500 Total Return Index
    "IEF",      # Intermediate (7-10Y iShares 7-10 Year Treasury Bond)
    "TLT",      # LT Treasuries (iShares 20+ Year Treasury Bond)
    "TIP",      # Inflation-linked bonds (iShares TIPS Bond ETF)
    "GLD",      # Gold (LBMA Gold Price PM)
    "DBC",      # Commodities (DBIQ Optimum Yield Diversified Commodity Index Excess Return)
    SAFE        # Cash proxy (Bloomberg 1-3 Month T-Bill Index)
]

# Actifs risqués
RISKY = [a for a in assets if a != SAFE]
N = len(RISKY)
cost = 0.001

# Starting values : 2007-05
prices = yf.download(
    assets,
    start=data.index[0],
    end=pd.Timestamp.today().to_period("M").start_time.strftime("%Y-%m-%d"),    # Excludes the current month if still ongoing
    auto_adjust=True,
    progress=False
)["Close"]

monthlyPrices = prices.resample("ME").last()    # Prices

returns = monthlyPrices.pct_change(             # Returns (monthly)
    fill_method=None
).dropna()

returns.index = returns.index.to_period("M")
returns = returns[assets]

# Attention : on utilise les signaux de t-1 en t pour prédire t+1 (poids appliqués pour la période suivante, rendements attendus...)
signals = data["Regime"].copy()
signals.index = signals.index.to_period("M")
signals.index += 1

dataAllocation = returns.join(signals).dropna() # Rendements de t, signaux de t-1 correspondant comme proxy pour l'inflation en t, et extrapolation du régime pour t+1

# Conditional descriptive statistics
def regime_metrics(r, colRf=SAFE):

    # Rendements excédentaires
    excess = r.sub(r[colRf], axis=0)

    return pd.DataFrame({
        "Return": 12 * r.mean() * 100,
        "Excess Return": 12 * excess.mean() * 100,
        "Volatility": np.sqrt(12) * r.std() * 100,
        "Sharpe": (
            np.sqrt(12) * excess.mean()
            / excess.std().replace(0, np.nan)
        ),
        "N": r.count()
    })

def regime_varcov(r):
    return r.cov()

def cov_to_corr(cov):
    std = np.sqrt(np.diag(cov))
    corr = cov / np.outer(std, std)
    corr = pd.DataFrame(corr, index=cov.index, columns=cov.columns)
    return corr

# Statistiques
results = []
varcovMat = {}
varcorrMat = {}
excess = {}
excessReturns = dataAllocation[assets].sub(dataAllocation[SAFE], axis=0).join(
    dataAllocation["Regime"]
).dropna()

for regime in regime_order:
    return_regime = dataAllocation.loc[
        dataAllocation["Regime"] == regime,
        returns.columns
    ]
    
    excess_regime = excessReturns.loc[
        excessReturns["Regime"] == regime,
        returns.columns
    ]

    metrics = regime_metrics(return_regime, SAFE)

    metrics["Regime"] = regime
    metrics.index.name = "Asset"

    results.append(metrics.reset_index())

    # Excess return
    excess[regime] = excess_regime.mean()
    
    # Variance-covariance
    varcov = regime_varcov(return_regime)
    varcovMat[regime] = varcov

    # Correlations
    varcorrMat[regime] = cov_to_corr(varcov)
    
results = pd.concat(results, ignore_index=True)

metric_order = [
    "Return",
    "Excess Return",
    "Volatility",
    "Sharpe"
]

table = results.pivot(
    index="Asset",
    columns="Regime",
    values=metric_order
).swaplevel(0, 1, axis=1)

table = table.reindex(
    index=returns.columns,
    columns=pd.MultiIndex.from_product([
        regime_order,
        metric_order
    ])
)

print(table.round(2))

# Figure - Conditional returns heatmap
matrix = results.pivot(
    columns="Asset",
    index="Regime",
    values="Return"
).reindex(
    columns=returns.columns,
    index=regime_order
)

# Heatmap des performances par régime
fig, ax = plt.subplots(figsize=(12, 5))

limit = np.nanmax(np.abs(matrix.values))

im = ax.imshow(
    matrix.values,
    cmap="RdBu",
    vmin=-limit,
    vmax=limit,
    aspect="auto"
)

ax.set_xticks(
    np.arange(len(matrix.columns)),
    matrix.columns
)

ax.set_yticks(
    np.arange(len(matrix.index)),
    matrix.index
)

for i in range(len(matrix.index)):
    for j in range(len(matrix.columns)):

        value = matrix.iloc[i, j]

        ax.text(
            j, i, f"{value:.1f}%",
            ha="center", va="center",
            color="white"
            if abs(value) > limit * 0.6
            else "black"
        )

fig.colorbar(
    im, ax=ax,
    label="Annualised excess return (%)"
)

ax.set_title(
    "Asset performance across inflation regimes",
    loc="left", fontweight="bold"
)

plt.tight_layout()
plt.show()


# Figure - Conditional correlations heatmap
fig, axes = plt.subplots(2, 2, figsize=(14, 12), constrained_layout=True)

vmin, vmax = -1, 1
norm = TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)

for ax, regime in zip(axes.flat, regime_order):
    mat = varcorrMat[regime].loc[assets, assets]

    im = ax.imshow(mat.values, norm=norm, cmap="RdBu_r")

    ax.set_title(regime, loc="left", fontweight="bold")
    ax.set_xticks(range(len(assets)))
    ax.set_yticks(range(len(assets)))
    ax.set_xticklabels(assets, rotation=45, ha="right")
    ax.set_yticklabels(assets)

    # annotations
    for i in range(len(assets)):
        for j in range(len(assets)):
            value = mat.iloc[i, j]
            ax.text(
                j, i, f"{value:.2f}",
                ha="center", va="center",
                fontsize=8,
                color="white" if abs(value) > 0.5 else "black"
            )

cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.92)
cbar.set_label("Correlation")

fig.suptitle(
    "Cross-Asset Correlations Across Inflation Regimes",
    fontsize=16,
    fontweight="bold"
)
plt.show()


# Poids par régime (in-sample) - Compass
weights = {}

Sig = dataAllocation[RISKY].cov().to_numpy()         # Full var-cov matrix (unconditional)
R = dataAllocation[RISKY]                            # Full returns
rf = dataAllocation[SAFE]                            # Full risk-free return
excessReturns = R.mean()-rf.mean()                   # Full xsReturns
Mu = R.mean()-rf.mean()

for reg in regime_order:
    print(f"Regime : {reg}")
    R_Reg = dataAllocation.loc[dataAllocation["Regime"] == reg, RISKY]
    rf_Reg = dataAllocation.loc[dataAllocation["Regime"] == reg, SAFE].mean()
    SigReg = R_Reg.cov().to_numpy()
    weights[reg] = xStarOpt(SigReg, R_Reg.mean(), rf_Reg.mean())
    print("")

regimeWeights = pd.DataFrame(
    index=dataAllocation.index,
    columns=RISKY,
    dtype=float
)

for date, row in dataAllocation.iterrows():
    reg = row["Regime"]
    regimeWeights.loc[date] = weights[reg]

# Unconditional 
print(f"Unconditional")
weights["Unconditional"] = xStarOpt(Sig, R.mean(), rf.mean())
print("")

# Long equities (S&P 500)
print(f"Long equities")
weights["Long equities"] = np.zeros(N)
weights["Long equities"][0] = 1
X = weights["Long equities"]

# Annualised metrics
print("Sum of weights:", X.sum())
print("Expected portfolio return:", 12 * (X @ R.mean()))
print("Expected excess return:", 12 * (X @ Mu))
print("Expected volatility:", np.sqrt(12 * (X @ Sig @ X)))
print("Sharpe ratio:", np.sqrt(12) * (X @ Mu) / np.sqrt(X @ Sig @ X))
print("")


# Inflation compass (MVO conditional regimes)
print(f"Inflation compass strategy")
rReg = (R * regimeWeights).sum(axis=1, skipna=False)
sigReg = rReg.var()
muReg = rReg - rf

# Annualised metrics
print("Sum of weights:", regimeWeights.sum(axis=1).mean())
print("Portfolio return:", 12 * rReg.mean())
print("Excess return:", 12 * muReg.mean())
print("Volatility:", np.sqrt(12 * sigReg))
print("Sharpe ratio:", np.sqrt(12) * muReg.mean() / np.sqrt(sigReg))

# Transaction cost
turnover = regimeWeights.diff().abs().sum(axis=1) # Sum abs(x_{i,t} - x_{i,t-1}) 
transactionCosts = turnover * cost
rRegNet = rReg - transactionCosts
muRegNet = rRegNet - rf

print("")
print("Average annual costs (%):", transactionCosts.mean() * 12 * 100)
# Annualised net metrics
print("Portfolio return:", 12 * rRegNet.mean())
print("Excess return:", 12 * muRegNet.mean())
print("Volatility:", np.sqrt(12) * rRegNet.std())
print("Sharpe ratio:", np.sqrt(12) * muRegNet.mean() / rRegNet.std())
print("")


# ============================================================
# INFLATION COMPASS — DYNAMIC PORTFOLIO ALLOCATION
# ============================================================

W = regimeWeights.copy() * 100
regimes = dataAllocation["Regime"].reindex(W.index)

W.index = pd.PeriodIndex(W.index, freq="M").to_timestamp()
regimes.index = W.index

# Asset colors
asset_colors = [
    "#2B3A67",  # S&P 500
    "#607D9B",  # IEF
    "#A9BBD5",  # TLT
    "#76948D",  # TIP
    "#C4AA70",  # GLD
    "#987769"   # DBC
]

# Regime colors — same palette as inflation regime chart
regime_colors = {
    "Disinflation - Transitory": "#A9BBD5",
    "Disinflation - Persistent": "#2F6AA6",
    "Inflation - Transitory": "#E3AA60",
    "Inflation - Persistent": "#C3552A"
}

regime_labels = {
    "Disinflation - Transitory": "DT",
    "Disinflation - Persistent": "DP",
    "Inflation - Transitory": "IT",
    "Inflation - Persistent": "IP"
}

fig, ax = plt.subplots(figsize=(15, 5))

# ============================================================
# 1. REGIME SHADING
# ============================================================

blocks = regimes.ne(regimes.shift()).cumsum()

for _, episode in regimes.groupby(blocks):

    reg = episode.iloc[0]
    start = episode.index[0]
    end = episode.index[-1] + pd.DateOffset(months=1)

    ax.axvspan(
        start, end,
        color=regime_colors[reg],
        alpha=0.15,
        linewidth=0,
        zorder=0
    )

    # Label sufficiently long episodes
    if len(episode) >= 6:

        midpoint = start + (end - start) / 2

        ax.text(
            midpoint, 1.02,
            regime_labels[reg],
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=8,
            color=regime_colors[reg],
            fontweight="bold"
        )

# ============================================================
# 2. STACKED PORTFOLIO WEIGHTS
# ============================================================

# Extend last allocation to cover the full final month
W.loc[W.index[-1] + pd.DateOffset(months=1)] = W.iloc[-1]

ax.stackplot(
    W.index,
    W.clip(lower=0).T.to_numpy(),
    colors=asset_colors,
    step="post",
    alpha=0.95,
    zorder=2
)

ax.stackplot(
    W.index,
    W.clip(upper=0).T.to_numpy(),
    colors=asset_colors,
    step="post",
    alpha=0.95,
    zorder=2
)

# ============================================================
# 3. FORMATTING
# ============================================================

ax.axhline(0, color="black", lw=0.8, zorder=3)
ax.axhline(100, color="black", lw=0.8,
           ls="--", alpha=0.6, zorder=3)

ax.set_ylabel("Portfolio weights")
ax.yaxis.set_major_formatter(PercentFormatter(100))

ax.xaxis.set_major_locator(mdates.YearLocator(2))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

ax.set_xlim(W.index.min(), W.index.max())
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.15)
ax.set_axisbelow(True)

# ============================================================
# 4. LEGENDS
# ============================================================

asset_handles = [
    Patch(facecolor=color, label=asset)
    for asset, color in zip(W.columns, asset_colors)
]

asset_legend = ax.legend(
    handles=asset_handles,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.10),
    ncol=len(W.columns),
    frameon=False,
    fontsize=10
)

ax.add_artist(asset_legend)

regime_handles = [
    Patch(
        facecolor=color,
        alpha=0.35,
        label=f"{regime_labels[reg]}: {reg}"
    )
    for reg, color in regime_colors.items()
]

ax.legend(
    handles=regime_handles,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.19),
    ncol=4,
    frameon=False,
    fontsize=9
)

plt.tight_layout()

plt.savefig(
    "Inflation_Compass_Allocation_IS.pdf",
    bbox_inches="tight"
)

plt.show()



# ============================================================
# OUT-OF-SAMPLE ALLOCATION
# ============================================================

# Over the period (2019-...) up to currrent date (sample) we get the relevant metrics
def estimateWeights(sample):

    R = sample[RISKY].mean().to_numpy()
    rf = sample[SAFE].mean()
    Sig = sample[RISKY].cov().to_numpy()

    return xStarOpt(Sig, R, rf, False) # Get the weights for t+1

# Starting OOS...
START_OOS = pd.Period("2019-06", freq="M")
MIN_REGIME = 12 # At least 12 observations per regime to compute the metrics, optimise the weights (run the OOS overall)
lambdas = [0.25, 0.50, 0.75] # Pour le SCE (avant Wald)

weightsCompassOOS = {}
weightsUncondOOS = {}
weights6040OOS = {}
weightsEquityOOS = {}
weightsJudgmentOOS = {
    l: {} for l in lambdas
}

for date in dataAllocation.index:
    # We compute targeted weights for each OOS date from 2019-01 to now
    # Investment date (t+1)
    nextDate = date + 1

    if nextDate < START_OOS:
        continue

    if nextDate not in returns.index:
        continue

    # Historical information available up to date t (included)
    sample = dataAllocation.loc[:date]

    # Latest observable regime (reference month t-1) already shifted
    reg = dataAllocation.loc[date, "Regime"]

    # Unconditional MVO
    X_Uncond = estimateWeights(sample)

    # Conditional MVO
    trainReg = sample.loc[sample["Regime"] == reg]

    if len(trainReg) >= MIN_REGIME:
        X_Compass = estimateWeights(trainReg)
    else:
        X_Compass = X_Uncond.copy()
        print(f"To few data to compute the conditional weights ({date})")

    # Store weights at investment date t+1
    # Long equities
    X_Equity = np.zeros(len(RISKY))
    X_Equity[RISKY.index("^SP500TR")] = 1.

    # 60/40 portfolio
    X_6040 = np.zeros(len(RISKY))
    X_6040[RISKY.index("^SP500TR")] = 0.60
    X_6040[RISKY.index("IEF")] = 0.40

    # Judgment-augmented allocation
    for l in lambdas:
        X_Judgment = X_6040 + l * (X_Compass - X_6040)
        weightsJudgmentOOS[l][nextDate] = X_Judgment
    
    # Store target weights at investment date t+1
    weightsUncondOOS[nextDate] = X_Uncond
    weightsCompassOOS[nextDate] = X_Compass
    weightsEquityOOS[nextDate] = X_Equity
    weights6040OOS[nextDate] = X_6040


# Convert to DataFrames...
weightsCompassOOS = pd.DataFrame.from_dict(
    weightsCompassOOS,
    orient="index",
    columns=RISKY
)

weightsUncondOOS = pd.DataFrame.from_dict(
    weightsUncondOOS,
    orient="index",
    columns=RISKY
)

# Long equities
weightsEquityOOS = pd.DataFrame.from_dict(
    weightsEquityOOS,
    orient="index",
    columns=RISKY
)

# 60/40 portfolio
weights6040OOS = pd.DataFrame.from_dict(
    weights6040OOS,
    orient="index",
    columns=RISKY
)

# Net performances
def portfolioBacktest(W, returns, cost=0.001):

    # Realised asset returns
    R = returns.loc[W.index, W.columns]

    # Gross portfolio returns
    rGross = (W * R).sum(axis=1, skipna=False)

    # Weights after market movements
    driftedWeights = (
        W * (1 + R)
    ).div(1 + rGross, axis=0)

    # Actual turnover
    turnover = (
        W - driftedWeights.shift(1)
    ).abs().sum(axis=1, skipna=False)

    # No initial allocation cost
    turnover.iloc[0] = 0

    # Transaction costs
    costs = turnover * cost

    # Net portfolio returns
    rNet = rGross - costs

    return pd.DataFrame({
        "Gross Return": rGross,
        "Net Return": rNet,
        "Turnover": turnover,
        "Costs": costs
    })
    

# Application performances nettes sur les 3 stratégies
backtest = {
    "Inflation Compass": portfolioBacktest(
        weightsCompassOOS, returns
    ),

    "Unconditional": portfolioBacktest(
        weightsUncondOOS, returns
    ),

    "Long equities": portfolioBacktest(
        weightsEquityOOS, returns
    ),
    
    "60 / 40 portfolio": portfolioBacktest(
        weights6040OOS, returns
    )
}

for l in lambdas:

    W = pd.DataFrame.from_dict(
        weightsJudgmentOOS[l],
        orient="index",
        columns=RISKY
    )

    backtest[f"Judgment Compass - {l:.0%}"] = (
        portfolioBacktest(W, returns)
    )
    
# Display results
resultsOOS = {}

for strategy, bt in backtest.items():

    r = bt["Net Return"]
    rf = returns.loc[r.index, SAFE]

    mu = r - rf

    wealth = (1 + r).cumprod()
    drawdown = wealth / wealth.cummax().clip(lower=1) - 1

    resultsOOS[strategy] = {

        "Gross Return (%)":
            12 * bt["Gross Return"].mean() * 100,

        "Annual Costs (%)":
            12 * bt["Costs"].mean() * 100,

        "Net Return (%)":
            12 * r.mean() * 100,

        "Net Excess Return (%)":
            12 * mu.mean() * 100,

        "Volatility (%)":
            np.sqrt(12) * r.std() * 100,

        "Net Sharpe":
            np.sqrt(12) * mu.mean() / r.std(),

        "Max Drawdown (%)":
            drawdown.min() * 100,

        "Monthly Turnover (%)":
            bt["Turnover"].mean() * 100,

        "N": r.count()
    }

resultsOOS = pd.DataFrame(resultsOOS).T

print(resultsOOS.round(2))



# ============================================================
# CROSS-ASSET ALLOCATION VIEWS
# ============================================================
# Excess returns
xsReturns = dataAllocation[RISKY].sub(
    dataAllocation[SAFE], axis=0
)

# Unconditional annualised expected excess returns
Mu = 12 * xsReturns.mean() * 100

# Conditional annualised expected excess returns
MuReg = xsReturns.groupby(
    dataAllocation["Regime"]
).mean() * 12 * 100
MuReg = MuReg.reindex(regime_order)

# Conditional vs unconditional returns
deltaMu = MuReg.sub(Mu, axis=1).T

# Neutral band: +/- 2 annualised percentage points
threshold = 2.

preferences = deltaMu.apply(
    lambda col: np.select(
        [col > threshold, col < -threshold],
        ["OW", "UW"],
        default="N"
    )
)

display(preferences)
display(deltaMu.round(2))


# Figure : cross-assets allocation
scores = preferences.replace({
    "UW": -1,
    "N": 0,
    "OW": 1
}).astype(float)

cmap = ListedColormap([
    "#E9C4BB",
    "#F0F0F0",
    "#B8D5C2"
])

norm = BoundaryNorm(
    [-1.5, -0.5, 0.5, 1.5], cmap.N
)

fig, ax = plt.subplots(figsize=(11, 5))

ax.imshow(scores, cmap=cmap, norm=norm, aspect="auto")

ax.set_xticks(
    range(4),
    ["Disinflation\nTransitory",
     "Disinflation\nPersistent",
     "Inflation\nTransitory",
     "Inflation\nPersistent"]
)

ax.set_yticks(
    range(len(RISKY)),
    ["US Equities",
     "Intermediate Treasuries",
     "Long Treasuries",
     "Inflation-linked Bonds",
     "Gold",
     "Commodities"]
)

for i in range(len(RISKY)):
    for j in range(4):

        ax.text(
            j, i,
            f"{preferences.iloc[i, j]}\n"
            f"{deltaMu.iloc[i, j]:+.1f} pp",
            ha="center",
            va="center",
            fontsize=11,
            fontweight="medium"
        )

# ax.set_title(
#     "The Inflation Compass — Cross-Asset Allocation Implications",
#     loc="left",
#     fontsize=13,
#     fontweight="bold",
#     pad=20
# )

ax.tick_params(length=0)

for spine in ax.spines.values():
    spine.set_visible(False)

plt.tight_layout()

plt.savefig(
    "CrossAssetAllocationImplications.pdf",
    bbox_inches="tight"
)

plt.show()