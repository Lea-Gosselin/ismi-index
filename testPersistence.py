from fismi.io import load_input, save_persistence, load_config
from fismi.models import estimate_persistence
from fismi.models.kalAlgoArma import objective, objective_scaled
from fismi.maths import rmse, localProjections, rollingLocalProjections, lrTest, information_criterion, mle_inference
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
from dotenv import load_dotenv
from statsmodels.tools.numdiff import approx_hess3
from pathlib import Path

# Path
ROOT = Path(__file__).resolve().parents[2]

# Load private environment variables
load_dotenv(ROOT / ".env")

# ["US", "EA", "UK", "JP"]

for country in ["US"]:
    config = load_config(country)
    params = config["data"] 
    target = config["persistence"]["target"].upper()
    startDate = config["persistence"]["startDate"].upper()
    p = config["persistence"]["p_lag"]
    q = config["persistence"]["q_lag"]
    inf_lag = config["persistence"]["inflation_lag"]
    model_name = config['persistence']['model']
    cMu = config["persistence"]["estimate_mu"]
    cRho = config["persistence"]["estimate_rho_bar"]
    
    print(f"\n--- {country} ---")
    headPrices, _, prices = load_input(country)

    if target == "HEADLINE":
        prices = headPrices
    
    pi = np.log(prices[target]).diff(inf_lag).dropna()
    pi = pi.loc[pi.index >= startDate]
    
    headlineY = np.log(headPrices.loc[headPrices.index >= startDate, "HEADLINE"]).diff(12).dropna()
    headlineM = np.log(headPrices.loc[headPrices.index >= startDate, "HEADLINE"]).diff(1).dropna()

    ## 1) Estimate an ARMA(p,q) on the full sample
    arma = ARIMA(
        pi,
        order=(p, 0, q),
        trend="c",
        enforce_stationarity=True,
        enforce_invertibility=True
    )
    
    # Exclude the first likelihood contribution consistently with TVP-ARMA algorithm
    arma.loglikelihood_burn = 1
    model = arma.fit()
    print(model.summary())

    # ACF and PACF
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))

    plot_acf(pi, lags=36, ax=axes[0, 0])
    axes[0, 0].set_title("ACF")

    plot_pacf(pi, lags=36, ax=axes[0, 1], method="ywm")
    axes[0, 1].set_title("PACF") 

    plot_acf(model.resid, lags=36, ax=axes[1, 0])
    axes[1, 0].set_title("Residuals (ACF)")

    plot_pacf(model.resid, lags=36, ax=axes[1, 1], method="ywm")
    axes[1, 1].set_title("Residuals (PACF)")

    for ax in axes.flat:
        ax.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.show()

    # Start estimation...
    persistence = estimate_persistence(
        prices=prices,
        config=config,
    )

    path = save_persistence(country, persistence)

    estParams = persistence["parameters"]
    
    print(f"------- Estimation success -------")
    print(f"Message : {persistence['optimization']['success']}")

    print("----- Log-likelihood and IC -----")    

    k = len(estParams)
    T = len(persistence['results'])
    tvp_nll = persistence['optimization']['fun']
    aic, bic = information_criterion(tvp_nll, k, T)   
    print(f"ARMA({p},{q}) full data, constant parameters : NLL = {-model.llf}, AIC = {model.aic}, BIC = {model.bic}")
    print(f"KF and MLE, varying persistence : NLL = {tvp_nll}, AIC = {aic}, BIC = {bic}")
    
    print("----- Initial parameters -----")
    initParams = config['persistence']['initial_params']
    print(f"Mu bar = {initParams[0]}")
    print(f"Rho bar = {initParams[1]}")
    for i in range(2,2+q):
        print(f"MA({i-1}) coefficient = {initParams[i]}")
    print(f"Std. inflation innovations = {initParams[-2]}")
    print(f"Std. state innovations = {initParams[-1]}")

    print("----- Estimated parameters -----")
    print(f"Mu bar = {estParams[0]}")
    print(f"Rho bar = {estParams[1]}")
    for i in range(2,2+q):
        print(f"MA({i-1}) coefficient = {estParams[i]}")
    print(f"Std. inflation innovations = {estParams[-2]}")
    print(f"Var. inflation innovations = {(estParams[-2])**2}")
    print(f"Std. state innovations = {estParams[-1]}")
    print(f"Var. state innovations = {(estParams[-1])**2}")

    rho = persistence["results"]["RhoSmoothed"]

    print("")
    rhoMean = rho.mean()
    rhoVar = rho.var(ddof=1)
    rhoStd = rho.std(ddof=1)

    print(f"Mean persistence: {rhoMean:.4f}")
    print(f"Std. deviation: {rhoStd:.4f}")


    # Significativité des paramètres estimés par MLE (Hessienne)
    scale = []
    if cMu:
        scale.append(0.001)
        
    if cRho:
        scale.append(1)

    if q > 0:
        scale += [(1)] * q
        
    scale += [
        (0.001),              # Sigma Epsilon
        (0.1)                 # Sigma U
    ]
    S = np.diag(scale)
    names = ["Mu", "Rho", *[f"MA({i+1})" for i in range(q)], "Sig. E", "Sig. U"]
    
    # # Commentée car trop approximative et sur-estime largement
    # print("")
    # print("METHOD 1 — L-BFGS-B INVERSE HESSIAN")
    # print("")
    
    # vcov_lbfgs = persistence["optimization"]["hess_inv"]

    # inference = mle_inference(
    #     vcov=vcov_lbfgs,
    #     params=estParams,
    #     names=names
    # )

    # print(inference.round(6))
    
    # # Valeurs propres et condition number
    # S_inv = np.diag(1 / np.asarray(scale))

    # vcov_lbfgs_scaled = S_inv @ vcov_lbfgs @ S_inv.T

    # print("L-BFGS-B eigenvalues:")
    # print(np.linalg.eigvalsh(vcov_lbfgs_scaled))

    # print("L-BFGS-B condition number:")
    # print(np.linalg.cond(vcov_lbfgs_scaled))
    
    
    # Numerical Hessian
    print("")
    print("METHOD — NUMERICAL HESSIAN")
    print("")

    # Scale or not, does not change the NLL
    print(f"NLL : {objective(estParams, pi, cRho, cMu)}")
    print(f"NLL scaled : {objective_scaled(estParams / scale, pi, scale, cRho, cMu)}")
    print("")
    
    H_scaled = approx_hess3(
        estParams / scale,
        lambda x: objective_scaled(
            x, pi, scale, cRho, cMu
        ),
        epsilon=1e-4
    )

    H_scaled = (H_scaled + H_scaled.T) / 2

    if np.any(np.linalg.eigvalsh(H_scaled) <= 0):
        raise ValueError("Hessian is not positive definite.")

    vcov_scaled = np.linalg.inv(H_scaled)
    
    # Covariance matrix in scaled coordinates
    vcov_scaled = np.linalg.inv(H_scaled)
    vcov = S @ vcov_scaled @ S.T
    
    inferenceBis = mle_inference(
        vcov=vcov,
        params=estParams,
        names=[
            "Mu",
            "Rho",
            *[f"MA({i+1})" for i in range(q)],
            "Sig. E",
            "Sig. U"
        ]
    )

    print(inferenceBis.round(6))
    print("Numerical Hessian eigenvalues:")
    print(np.linalg.eigvalsh(H_scaled))

    print("Numerical Hessian condition number:")
    print(np.linalg.cond(H_scaled))
    
    # Robustesse de fiabilité numérique de la Hessienne analytique
    print("")
    print("ROBUSTNESS — NUMERICAL HESSIAN")
    print("")
    
    results = {}

    for eps in [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]:

        H = approx_hess3(
            estParams / scale,
            lambda x: objective_scaled(
                x, pi, scale, cRho, cMu
            ),
            epsilon=eps
        )

        H = (H + H.T) / 2

        eigenvalues = np.linalg.eigvalsh(H)

        if np.any(eigenvalues <= 0):
            print(f"Invalid Hessian: epsilon={eps}")
            continue

        V = S @ np.linalg.inv(H) @ S.T

        results[eps] = np.sqrt(np.diag(V))

    robustness = pd.DataFrame(results, index=names)

    print(robustness.round(8))


    # LR test
    print("")
    print("NLL Ratio Test")
    print("")
    lrTest(-model.llf, tvp_nll)

    print("Saved:", path)


    # ============================================================
    # 0. PREPARE DATA
    # ============================================================
    df = persistence["results"].copy()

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
    
    std = mom.std()
    nrmse = (rmseMoM*100) / std

    print(f"RMSE:  {rmseMoM:.6f}")
    print(f"NRMSE: {nrmse:.4f}")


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

    # ============================================================
    # 3. DIAGNOSIS
    # ============================================================
    Kt = df["KalmanGain"]
    Err = df["Residuals"]
    stdY = np.sqrt(df["forecastVarY"])
    innovationErr = Err / stdY  # Standardized one-step-ahead innovations
    arimaErr = model.standardized_forecasts_error[0][1:]
    # ============================================================
    # RESEARCH FIGURE STYLE
    # ============================================================

    RED = "#F06449"
    BLUE = "#2255E8"
    ORANGE = "#F4A340"
    TEAL = "#27A59A"
    INK = "#263445"
    MUTED = "#9AA8B5"
    BLACK = "#111111"
    DARK = "#4D4D4D"
    MID = "#7A7A7A"
    LIGHT = "#BDBDBD"
    BAND = "#D9D9D9"
    GRID = "#E6E6E6"

    def save_research_figure(fig, name):
        fig.savefig(
            f"{name}.pdf",
            bbox_inches="tight"
        )
        fig.savefig(
            f"{name}.png",
            dpi=300,
            bbox_inches="tight"
        )

    # ============================================================
    # 1. MOM INFLATION AND FORECAST ERRORS
    # ============================================================

    fig, axes = plt.subplots(
        2, 1, figsize=(16, 8),
        sharex=True,
        constrained_layout=True
    )

    # Forecast errors (percentage points)
    errorMoM = np.asarray(mom.reindex(dates)) - np.asarray(forecastInflation)

    # Panel 1: MoM inflation
    axes[0].plot(
        dates, mom.reindex(dates),
        color=MUTED, lw=1.8,
        label="Observed MoM inflation"
    )

    axes[0].plot(
        dates, forecastInflation,
        color=BLUE, lw=1.5,
        linestyle="--",
        label=f"Reconstructed forecast (RMSE = {rmseMoM:.3f} pp)"
    )

    axes[0].set_title(f"{country} inflation (monthly)")
    axes[0].set_ylabel("Inflation (%)")
    axes[0].legend(loc="upper left")
    axes[0].grid(alpha=0.25)

    # Panel 2: Forecast errors
    axes[1].plot(
        dates, errorMoM,
        color=ORANGE, lw=1.3,
        label="Monthly inflation forecast errors"
    )

    axes[1].fill_between(
        dates, errorMoM, 0,
        color=ORANGE, alpha=0.12
    )

    axes[1].axhline(
        0, color="black", lw=0.8, alpha=0.5
    )

    axes[1].set_title("Monthly inflation forecast errors")
    axes[1].set_ylabel("Error (pp)")
    axes[1].legend(loc="upper left")
    axes[1].grid(alpha=0.25)

    for ax in axes:
        ax.grid(alpha=0.35)

        # Larger fonts
        ax.tick_params(axis="both", labelsize=14)
        ax.title.set_fontsize(18)
        ax.xaxis.label.set_fontsize(15)
        ax.yaxis.label.set_fontsize(15)
        ax.legend(loc="upper left", fontsize=13)

        # Dates every 2 years
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

        # Display dates on both panels
        ax.tick_params(axis="x", labelbottom=True)

        plt.setp(
            ax.get_xticklabels(),
            rotation=45,
            ha="right"
        )

    plt.show()

    # ============================================================
    # 3. TIME-VARYING INFLATION PERSISTENCE
    # ============================================================

    fig, ax = plt.subplots(figsize=(16, 5))

    # Confidence interval
    rhoLower = rhoFiltered - z90 * stdRho
    rhoUpper = rhoFiltered + z90 * stdRho

    # Smoothed coefficient
    ax.plot(
        dates,
        rhoSmoothed,
        color="black",
        lw=1.2,
        label=r"Smoothed $\rho_{t|T}$",
        zorder=4
    )

    # Filtered coefficient
    ax.plot(
        dates,
        rhoFiltered,
        color="#808080",
        lw=1.2,
        label=r"Filtered $\rho_{t|t}$",
        zorder=3
    )

    # Confidence interval
    ax.fill_between(
        dates,
        rhoLower,
        rhoUpper,
        color="#D9D9D9",
        alpha=0.5,
        linewidth=0,
        label="90% smoothed confidence interval",
        zorder=1
    )

    # Empirical mean
    ax.axhline(
        rhoSmoothed.mean(),
        color="#4D4D4D",
        lw=1.0,
        linestyle=":",
        label=rf"Sample mean $\bar{{\rho}}$ = {rhoSmoothed.mean():.3f}",
        zorder=2
    )

    # Unit persistence
    ax.axhline(
        1,
        color="black",
        lw=0.8,
        linestyle="-",
        label="Unit persistence",
        zorder=2
    )

    # Formatting
    ax.set_title(
        "Time-varying autoregressive coefficient",
        fontsize=12
    )

    ax.set_ylabel(r"AR coefficient ($\rho_t$)")

    ax.set_xlim(dates[0], dates[-1])

    ax.xaxis.set_major_locator(mdates.YearLocator(4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    # Grid
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#D0D0D0", linewidth=0.7)
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.5)

    # Borders
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Legend
    ax.legend(
        loc="upper left",
        frameon=False,
        fontsize=10
    )

    plt.tight_layout()
    plt.show()

    # ============================================================
    # 4. KALMAN GAIN AND FORECAST ERRORS
    # ============================================================

    fig, axes = plt.subplots(
        2, 1, figsize=(16, 8),
        sharex=True,
        constrained_layout=True
    )

    # Panel 1: Kalman gain for persistence
    axes[0].plot(
        dates, Kt,
        color=BLUE, 
        label=r"Kalman gain for persistence $K_t^\rho$"
    )

    axes[0].axhline(
        0, color="black", lw=0.8, alpha=0.5
    )

    axes[0].set_title("Kalman gain")
    axes[0].set_ylabel(r"$K_t^\rho$")
    axes[0].legend(loc="upper left")
    axes[0].grid(alpha=0.25)

    # Panel 2: Standardized innovations
    axes[1].plot(
        dates, innovationErr,
        color=ORANGE, 
        label=r"Standardized innovation $z_t$"
    )

    axes[1].axhline(
        0, color="black", lw=0.8, alpha=0.5
    )

    for bound in [-1.96, 1.96]:
        axes[1].axhline(
            bound,
            color="red", ls="--", lw=1,
            alpha=0.7
        )

    axes[1].set_title("Standardized Kalman innovations")
    axes[1].set_ylabel(r"$e^y_t / \sqrt{P^y_{t|t-1}}$")
    axes[1].legend(loc="upper left")
    axes[1].grid(alpha=0.25)

    for ax in axes:
        ax.grid(alpha=0.35)

        # Larger fonts
        ax.tick_params(axis="both", labelsize=14)
        # ax.title.set_fontsize(18)
        # ax.xaxis.label.set_fontsize(15)
        # ax.yaxis.label.set_fontsize(15)
        ax.legend(loc="upper left")

        # Dates every 2 years
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

        # Display dates on both panels
        ax.tick_params(axis="x", labelbottom=True)

        plt.setp(
            ax.get_xticklabels(),
            rotation=45,
            ha="right"
        )

    plt.show()

    # Fixed ARMA
    print("")
    print("ARIMA standardised forecast errors")
    print("")
    results = residual_diagnostics(
        z=arimaErr,
        p=p,
        q=q
    )
    
    dfDiagnostics = pd.DataFrame.from_dict(
        results,
        orient="index",
        columns=[f"ARMA({p},{q})"]
    )
    print(dfDiagnostics.round(4))
    
    # Diagnostiques sur les résidus ...
    results = residual_diagnostics(
        z=innovationErr,
        p=p,
        q=q
    )
        
    plot_residual_diagnostics(
        z=innovationErr,
        name=f"{country} : ARMA({p},{q})",
        lags=36
    )
    
    dfDiagnostics = pd.DataFrame.from_dict(
        results,
        orient="index",
        columns=[f"TVP-ARMA({p},{q})"]
    )
    print(dfDiagnostics.round(4))
    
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
    
    fig, ax = plt.subplots(figsize=(12, 5))

    ax.fill_between(
        IRF.index, IC10, IC90,
        color="steelblue", alpha=0.15,
        label="90% confidence interval"
    )

    ax.fill_between(
        IRF.index, SDMinus, SDPlus,
        color="steelblue", alpha=0.25,
        label="±1 standard error"
    )

    ax.plot(
        IRF.index, IRF,
        color="darkblue", 
        label="Impulse response"
    )

    ax.axhline(0, color="black", lw=0.8)

    ax.set(
        title="Inflation persistence — Local projections",
        xlabel="Horizon (months)",
        ylabel="Impulse response",
        xticks=IRF.index
    )

    ax.legend(frameon=False)
    ax.grid(alpha=0.5)

    plt.tight_layout()
    plt.show()
    
    # Rolling IRF
    LP = rollingLocalProjections(
        pi
    )
    
    correl = pi.rolling(60).corr(pi.shift(1))
    
    # Figure...
    fig, ax = plt.subplots(figsize=(16, 5))

    ax.plot(
        LP["IRF1"],
        color=MID,
        lw=1.2,
        linestyle="--",
        label="Rolling local projections — IRF(1)"
    )

    ax.plot(
        rhoFiltered + estParams[2],
        lw=1.2,
        color="black",
        label="TVP-ARMA — IRF(1)"
    )

    # Smoothed IC 90% on filtered coefficient
    irf = rhoFiltered + estParams[2] 
    rhoLower = irf - z90 * stdRho
    rhoUpper = irf + z90 * stdRho
    
    ax.fill_between(
        rhoFiltered.index,
        rhoLower,
        rhoUpper,
        color=MID, alpha=0.15,
        label="90% confidence interval"
    )
    
    ax.plot(
        correl,
        lw=1.2,
        color=DARK, linestyle=":",
        label="60-month rolling autocorrelation"
    )

    ax.axhline(0, color="black", lw=0.8)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.grid(False, axis="x")
    ax.set_axisbelow(True)

    ax.legend(
        frameon=False,
        loc="upper left",
        fontsize=10
    )

    ax.set_title("")
    ax.set_xlim(dates[0], dates[-1])

    ax.set(
        title="Inflation persistence and alternative measures",
        ylabel="Short-term propagation"
    )

    ax.legend(frameon=False)
    ax.grid(alpha=0.5)

    plt.tight_layout()
    plt.show()
    
    # Save to Excel - LP up to 12 month ahead
    dfLp = pd.DataFrame({
        "IRF": IRF,
        "CI90Lower": IC10,
        "CI90Upper": IC90,
        "SDLower": SDMinus,
        "SDUpper": SDPlus
    })

    dfLp.index.name = "Horizon"

    # Cumulative IRF (excluding the initial shock)
    dfLp["CumIRF"] = dfLp["IRF"].cumsum() - dfLp.loc[0, "IRF"]

    # Export
    dfLp.to_excel(f"{country}-LocalProjections.xlsx")
    
    # Save to Excel - Rolling LP and IRFs
    rollingDf = pd.DataFrame({
        "IRF 1 TVP-ARMA": irf,
        "CI90Lower": rhoLower,
        "CI90Upper": rhoUpper,
        "Sample rolling Autocorrelation": correl,
        "Rolling LP 1-month ahead": LP["IRF1"]
    })

    # Export
    rollingDf.to_excel(f"{country}-TV-LocalProjections.xlsx")