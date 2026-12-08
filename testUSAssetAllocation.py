from fismi.io import load_input, save_persistence, load_config
from fismi.models import estimate_persistence
from fismi.maths import rmse, localProjections, rollingLocalProjections
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
from fismi.maths import residual_diagnostics, plot_residual_diagnostics
import pandas as pd
import numpy as np
import matplotlib.dates as mdates
from scipy.stats import norm
import statsmodels.api as sm 
import os
from fismi.data import query
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.arima.model import ARIMA
from pathlib import Path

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
    mom = 100 * np.log(headline).diff(1)
    yoy = 100 * np.log(headline).diff(12)

    # Align with Kalman estimation dates
    dates = df.index
    mom = mom.reindex(dates)
    yoy = yoy.reindex(dates)
    
    # RMSE MoM
    forecastInflation = df['ForecastInflation'].values*100
    rmseMoM = rmse(mom.values/100, forecastInflation/100)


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
    irf1 = rhoFiltered + estParams[2]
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