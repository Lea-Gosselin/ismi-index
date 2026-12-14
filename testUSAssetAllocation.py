from fismi.io import load_input, save_persistence, load_config
from fismi.models import estimate_persistence
from fismi.maths import rmse, localProjections, rollingLocalProjections
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt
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

data["Y"] = data["MoM"].shift(-1) # Observed

# Echantillon commun à toutes les spécifications
data = data.dropna()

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
    smf.ols(formula, data=data).fit(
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
    data[f"Y_{h}"] = data["MoM"].shift(-h)

sample = data.dropna().copy()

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

    # Tests de prévision, In-Sample et OOS, headline YoY depuis 2002    
    def ols(train, variables, cible): # AR
        beta, _, _, _ = np.linalg.lstsq(train[variables], train[cible], rcond=None)
        return beta
    
    def compareForecast(d, start="1997-01", test="2019-01"):
        
        """Tous les modèles reposent sur les prévisions d'inflation mensuelles. Cumulées. MoM et YoY en 100 dif. log. de prix."""
        """d = Data doit comprendre les regresseurs, les variables observées."""
        
        y, m, ismi, irf, ismi_pos, ismi_neg = (d[c] for c in d.columns)
        
        # On vérifie la relation comptable entre MoM et YoY ; bloquant pour poursuivre sinon 
        if ((m.rolling(12).sum() - y).abs() > 1e-5).any():
            raise ValueError("Vérifier la cohérence MoM / YoY headline.")
        
        haut = irf.ge(0.10).astype(float).where(irf.notna()) # IRF > 10% alors au moins 1/5 d'un choc (quel qu'il soit) persiste au mois suivant
        positif = (ismi > 0).astype(float).where(ismi.notna())
        signaux = pd.DataFrame(
            dict(ISMI=ismi,
                 IRF=irf,
                 haut=haut,
                 positif=positif,
                 ismi_pos=ismi_pos,
                 ismi_neg=ismi_neg,
                 interaction=haut*positif)
            )
        ar_data = pd.DataFrame(dict(const=1., m=m, lagged=m.shift(-1))).loc[start:].dropna()
        ar_vars = ["const", "m"]
        ar_is = ols(ar_data, ar_vars, "lagged") # x_{t+1} = c + b x_{t} + e_t
        lignes = []

        for h in (1, 3, 6, 12):           
            base = pd.DataFrame({
                "mom": m,
                "mom_lag1": m.shift(1),
                "y": y,
            }, index=d.index)

            x_base = list(base.columns)

            specs = {
                "Direct cumul. AR": x_base,
                "ISMI": x_base + ["ismi_pos"],
                "Median Filter": x_base + ["haut"],
                "Regimes": x_base + ["positif", "haut", "interaction"],
            }
            
            # Cible future et inflation déjà acquise à la date d'origine
            acquis = m.rolling(12-h).sum() if h < 12 else 0.
            obs = base.join(signaux).assign(
                cumul=m.rolling(h).sum().shift(-h), # Cumul (obs.) \pi_{t+1} + \pi_{t+2} ... + \pi_{t+h} LHS eq. Direct
                acquis=acquis,                      # Acquis d'inflation YoY en t avec horizon h 100 Log (P_t / P_{t+h-12})
                realised=y.shift(-h),               # YoY réalisé forward-shifted pour le calcul des erreurs de prévision
                start=m                             # MoM contemporain
            ).dropna()
            
            obs = obs.loc[start:]
            
            directs_is = {nom: ols(obs, x, "cumul") for nom, x in specs.items()} # C(h)_t = c + \sum_i^h b_i x_{t-i} + e_t

            for t, row in obs.iterrows():
                for periode in ("In-sample", "OOS"):
                    if periode == "In-sample":
                        ar, directs = ar_is, directs_is
                    else:
                        if t < datetime.strptime(test, "%Y-%m"):
                            continue
                        # En t, seules les lignes s < t sont disponibles.
                        train_ar = ar_data.loc[ar_data.index < t]
                        ar = ols(train_ar, ar_vars, "lagged")

                        # La ligne directe datée s utilise le cumul de s+1 à s+h.
                        derniere_origine = t.to_period("M") - h
                        train = obs.loc[obs.index.to_period("M") <= derniere_origine]
                        directs = {
                            nom: ols(train, x, "cumul")
                            for nom, x in specs.items()
                        }
                    
                    # AR(1) mensuel : partir de m_t, prévoir chaque MoM et les sommer.
                    c, b = ar
                    pi_t = row["start"]
                    cumul_ar = sum(
                        b**k * pi_t + c * sum(b**i for i in range(k))
                        for k in range(1, h + 1)
                    )

                    ligne = {
                        "Period": periode if periode == "In-sample" else f"OOS {test}",
                        "Horizon": h,
                        "Origin": t,
                        "Cible": t + relativedelta(months=h),
                        "Realised": row["realised"],
                        "AR(1)": row["acquis"] + cumul_ar,
                    }

                    # Chaque régression directe prévoit déjà le cumul entier.
                    for nom, x in specs.items():
                        cumul_direct = row[x].to_numpy(dtype=float) @ directs[nom]
                        ligne[nom] = row["acquis"] + cumul_direct

                    lignes.append(ligne)

        MODELES = ["AR(1)", "Direct cumul. AR", "ISMI", "Median Filter", "Regimes"]
        previsions = pd.DataFrame(lignes)
        erreurs = previsions[MODELES].sub(previsions["Realised"], axis=0)
        groupes = [previsions["Period"], previsions["Horizon"]]
        rmse = erreurs.pow(2).groupby(groupes).mean().pow(0.5)
        tableau = rmse.add_prefix("RMSE ")
        tableau.insert(0, "N", erreurs.groupby(groupes).size())
        
        for ref in MODELES[:2]:
            gains = 100 * (1 - rmse.div(rmse[ref].replace(0, np.nan), axis=0))
            tableau = tableau.join(gains.drop(columns=ref).add_suffix(f" : gain % vs {ref}"))
                        
        return tableau.reset_index(), previsions, signaux
    
    # Run the comparison
    d = metrics[["CORE YoY", "CORE MoM", "ISMI", "TVP-ARMA IRF(1)"]].join(
        ismiDf[["ISMI_Pos", "ISMI_Neg"]],
        how="left",
        validate="one_to_one",
    ).sort_index()
    
    tableau, previsions, signaux = compareForecast(d, test="2019-01")
    
    # Représentation des prévisions In-Sample et OOS par horizon
    for periode in ("In-sample", "OOS 2019-01"):
        dfRes = previsions[previsions.Period == periode]
        
        for h in (1, 3, 6, 12):
            dfResH = dfRes[dfRes.Horizon == h]
            
            fig, ax = plt.subplots(figsize=(16, 5))
            line_infla, = ax.plot(
                dfResH.Cible,
                dfResH["Realised"]*100,
                color="firebrick", lw=1.5, 
                label=f"Year-on-year core inflation"
            )
                    
            line_ar, = ax.plot(
                dfResH.Cible,
                dfResH["AR(1)"]*100,
                linestyle="dotted",
                color="black", lw=2, label="AR(1)"
            )
            
            line_cumul, = ax.plot(
                dfResH.Cible,
                dfResH["Direct cumul. AR"]*100,
                color="darkblue", lw=1.5, label="Direct cumulative AR"
            )

            line_ismi, = ax.plot(
                dfResH.Cible,
                dfResH["ISMI"]*100,
                color="orange", lw=1.5, label="Direct cumulative AR - ISMI"
            )
            
            line_irf, = ax.plot(
                dfResH.Cible,
                dfResH["Median Filter"]*100,
                color="darkgreen", lw=1.5, label="Direct cumulative AR - IRF"
            )
            
            line_regime, = ax.plot(
                dfResH.Cible,
                dfResH["Regimes"]*100,
                color="darkgrey", lw=1.5, label="Direct cumulative AR - Regimes"
            )
        
            ax.set(
                title=f"{periode.upper()}: Observed and {h}-step forecast YoY core inflation",
                ylabel="%",
            )
        
            ax.legend(handles=[line_infla, line_ar, line_cumul, line_ismi, line_irf, line_regime], frameon=False)
            ax.grid(alpha=0.2)
        
            plt.tight_layout()
            plt.show()


### 1) Economic value
BLUE = "#2B3A67"
LIGHT_BLUE = "#7596B5"
MUTED = "#9CA3AF"
INK = "#20252E"

HORIZONS = [1, 3, 6, 12]
OOS_START = pd.Timestamp("2019-01-01")

OUTPUT = Path("EconomicValue")
OUTPUT.mkdir(exist_ok=True)

d = metrics[["Head. YoY", "Head. MoM","CORE YoY", "CORE MoM", "ISMI", "TVP-ARMA IRF(1)"]].join(
    ismiDf[["ISMI_Pos", "ISMI_Neg"]],
    how="left",
    validate="one_to_one",
).sort_index()
df = d.copy().sort_index()
df.index = pd.to_datetime(df.index).to_period("M").to_timestamp()

# Vérification de la fréquence mensuelle
assert df.index.is_unique

df = df.asfreq("MS")

for col in ["CORE MoM", "CORE YoY", "Head. MoM", "Head. YoY"]:
    df[col] *= 100

# ISMI conservé dans son unité initiale
df["IRF"] = df["TVP-ARMA IRF(1)"]
df["Weighted Momentum"] = df["ISMI"] * df["IRF"]

REGIONS = {
    "Core": ("CORE MoM", "CORE YoY"),
    "Headline": ("Head. MoM", "Head. YoY")
}




def fit_ols(data, variables, hac=True):

    X = sm.add_constant(
        data[variables], has_constant="add"
    )

    model = sm.OLS(data["Y"], X)

    if hac:
        return model.fit(
            cov_type="HAC",
            cov_kwds={"maxlags": 12}
        )

    return model.fit()


def stars(p):

    if p < 0.01:
        return "***"
    elif p < 0.05:
        return "**"
    elif p < 0.10:
        return "*"

    return ""

## A. Table 1 : Horse Race
# ============================================================
# TABLE 1 - HORSE RACE
# ============================================================

specs = {
    "Benchmark": ["MoM", "YoY"],

    "Momentum": [
        "MoM", "YoY", "ISMI"
    ],

    "Persistence": [
        "MoM", "YoY", "IRF"
    ],

    "Additive": [
        "MoM", "YoY", "ISMI", "IRF"
    ],

    "Weighted Momentum": [
        "MoM", "YoY", "Weighted Momentum"
    ],

    "Full Interaction": [
        "MoM", "YoY", "ISMI",
        "IRF", "Weighted Momentum"
    ]
}

table1 = {}
horseRaceModels = {}

for inflation, (mom, yoy) in REGIONS.items():

    data = df.rename(columns={
        mom: "MoM",
        yoy: "YoY"
    }).copy()

    data["Y"] = data["MoM"].shift(-1)

    data = data[
        ["Y", "MoM", "YoY", "ISMI",
         "IRF", "Weighted Momentum"]
    ].dropna()

    columns = {}

    for name, variables in specs.items():

        model = fit_ols(data, variables)

        horseRaceModels[(inflation, name)] = model

        row = {}

        for variable in model.params.index:

            row[variable] = (
                f"{model.params[variable]:.4f}"
                f"{stars(model.pvalues[variable])}"
            )

            row[f"SE {variable}"] = (
                f"({model.bse[variable]:.4f})"
            )

        row["Observations"] = int(model.nobs)
        row["R2"] = round(model.rsquared, 4)
        row["Adj. R2"] = round(model.rsquared_adj, 4)
        row["AIC"] = round(model.aic, 2)
        row["BIC"] = round(model.bic, 2)

        columns[name] = row

    order = [
        "const", "SE const",
        "MoM", "SE MoM",
        "YoY", "SE YoY",
        "ISMI", "SE ISMI",
        "IRF", "SE IRF",
        "Weighted Momentum", "SE Weighted Momentum",
        "Observations", "R2", "Adj. R2", "AIC", "BIC"
    ]

    table1[inflation] = (
        pd.DataFrame(columns)
        .reindex(order)
        .fillna("")
    )

    print(f"\nTABLE 1 - {inflation.upper()}")
    print(table1[inflation].to_string())


## B. Table 2 : in-sample forecasts
# ============================================================
# TABLE 2 - MULTI-HORIZON REGRESSIONS
# ============================================================

table2 = {}
horizonModels = {}
coefficients = []

for inflation, (mom, yoy) in REGIONS.items():

    data = df.rename(columns={
        mom: "MoM",
        yoy: "YoY"
    }).copy()

    variables = ["MoM", "YoY", "Weighted Momentum"]

    # Echantillon commun entre horizons
    for h in HORIZONS:
        data[f"Y_{h}"] = data["MoM"].shift(-h)

    data = data[
        variables + [f"Y_{h}" for h in HORIZONS]
    ].dropna()

    columns = {}

    for h in HORIZONS:

        sample = data[variables].copy()
        sample["Y"] = data[f"Y_{h}"]

        model = fit_ols(sample, variables)
        horizonModels[(inflation, h)] = model

        row = {}

        for variable in model.params.index:

            row[variable] = (
                f"{model.params[variable]:.4f}"
                f"{stars(model.pvalues[variable])}"
            )

            row[f"SE {variable}"] = (
                f"({model.bse[variable]:.4f})"
            )

        row["Observations"] = int(model.nobs)
        row["Adj. R2"] = round(model.rsquared_adj, 4)
        row["BIC"] = round(model.bic, 2)

        columns[f"{h}M"] = row

        ci = model.conf_int(alpha=0.10).loc[
            "Weighted Momentum"
        ]

        coefficients.append({
            "Inflation": inflation,
            "Horizon": h,
            "Beta": model.params["Weighted Momentum"],
            "SE": model.bse["Weighted Momentum"],
            "P-value": model.pvalues["Weighted Momentum"],
            "CI Lower": ci.iloc[0],
            "CI Upper": ci.iloc[1]
        })

    table2[inflation] = pd.DataFrame(columns)

    print(f"\nTABLE 2 - {inflation.upper()}")
    print(table2[inflation].to_string())

coefficients = pd.DataFrame(coefficients)

## Figure 
fig, ax = plt.subplots(figsize=(10, 5))

for inflation, color in [
    ("Core", BLUE),
    ("Headline", LIGHT_BLUE)
]:

    c = coefficients[
        coefficients["Inflation"] == inflation
    ].sort_values("Horizon")

    x = c["Horizon"].values
    beta = c["Beta"].values

    ax.plot(x, beta, "o-", color=color,
            lw=2, label=inflation)

    ax.fill_between(
        x,
        c["CI Lower"],
        c["CI Upper"],
        color=color,
        alpha=0.12
    )

ax.axhline(0, color=INK, lw=0.8, ls="--")

ax.set_xticks(HORIZONS)
ax.set_xlabel("Forecast horizon (months)")
ax.set_ylabel("Estimated coefficient")

ax.set_title(
    "Predictive content of persistent inflation shocks",
    loc="left", fontweight="bold"
)

ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.savefig(OUTPUT / "Coefficients.png", dpi=300)
plt.show()


# ============================================================
# TABLE 3 - YoY FORECASTING
# ============================================================

# True si MoM sont des différences de log-prix
# False si MoM sont calculés avec pct_change()
LOG_INFLATION = True

forecastSpecs = {
    "AR(1)": ["MoM"],

    "AR(1) + ISMI": [
        "MoM", "ISMI"
    ],

    "Weighted Momentum": [
        "MoM", "Weighted Momentum"
    ]
}

allForecasts = []
allResults = []

for inflation, (mom, yoy) in REGIONS.items():

    base = df.rename(columns={
        mom: "MoM",
        yoy: "YoY"
    }).copy()

    # Conversion en log-growth, en points de pourcentage
    if LOG_INFLATION:
        base["LogMoM"] = base["MoM"]
    else:
        base["LogMoM"] = 100 * np.log1p(
            base["MoM"] / 100
        )

    for h in HORIZONS:

        data = base.copy()

        # Inflation cumulée FUTURE sur h mois
        data["Y"] = sum(
            data["LogMoM"].shift(-j)
            for j in range(1, h + 1)
        )

        # Inflation déjà connue entrant dans le YoY futur
        if h < 12:
            data["Known"] = (
                data["LogMoM"].rolling(12 - h).sum()
            )
        else:
            data["Known"] = 0.0

        data["Target"] = (
            data.index + pd.DateOffset(months=h)
        )

        # YoY reconstruit effectivement réalisé
        data["Realised"] = data["Known"] + data["Y"]

        def to_yoy(x):
            if LOG_INFLATION:
                return x
            return 100 * np.expm1(x / 100)

        data = data[
            ["Y", "Known", "Realised", "Target",
             "MoM", "ISMI", "Weighted Momentum"]
        ].dropna()

        # ----------------------------------------------------
        # IN-SAMPLE
        # ----------------------------------------------------

        predIS = pd.DataFrame(index=data.index)

        predIS["Realised"] = to_yoy(data["Realised"])
        predIS["Target"] = data["Target"]

        for name, variables in forecastSpecs.items():

            model = fit_ols(data, variables, hac=False)

            predIS[name] = to_yoy(
                data["Known"] + model.fittedvalues
            )

        predIS["Period"] = "In-sample"

        # ----------------------------------------------------
        # OUT-OF-SAMPLE
        # ----------------------------------------------------

        predictions = []

        for origin in data.index:

            if origin < OOS_START:
                continue

            # Toutes les cibles d'estimation
            # doivent être connues à la date origin
            train = data.loc[
                data["Target"] <= origin
            ]

            if len(train) < 60:
                continue

            test = data.loc[[origin]]

            row = {
                "Origin": origin,
                "Target": test["Target"].iloc[0],
                "Realised": to_yoy(
                    test["Realised"].iloc[0]
                )
            }

            for name, variables in forecastSpecs.items():

                model = fit_ols(
                    train, variables, hac=False
                )

                X_test = sm.add_constant(
                    test[variables],
                    has_constant="add"
                )

                predictedCum = (
                    model.predict(X_test).iloc[0]
                )

                row[name] = to_yoy(
                    test["Known"].iloc[0] + predictedCum
                )

            predictions.append(row)

        if not predictions:
            continue

        predOOS = (
            pd.DataFrame(predictions)
            .set_index("Origin")
        )

        predOOS["Period"] = "OOS 2019+"

        # ----------------------------------------------------
        # EVALUATION
        # ----------------------------------------------------

        for pred in [predIS, predOOS]:

            period = pred["Period"].iloc[0]

            rmseBase = np.sqrt(np.mean(
                (pred["Realised"] - pred["AR(1)"])**2
            ))

            for name in forecastSpecs:

                errors = pred["Realised"] - pred[name]

                rmse = np.sqrt(np.mean(errors**2))

                allResults.append({
                    "Inflation": inflation,
                    "Period": period,
                    "Horizon": h,
                    "Model": name,
                    "N": len(pred),
                    "RMSE": rmse,
                    "MAE": np.mean(np.abs(errors)),
                    "RMSE Gain (%)":
                        100 * (1 - rmse / rmseBase),
                    "OOS R2 (%)":
                        100 * (1 - (rmse / rmseBase)**2)
                        if period == "OOS 2019+"
                        else np.nan
                })

            pred = pred.copy()
            pred["Inflation"] = inflation
            pred["Horizon"] = h
            pred.index.name = "Origin"

            allForecasts.append(pred.reset_index())


forecasts = pd.concat(
    allForecasts, ignore_index=True
)

forecastResults = pd.DataFrame(allResults)

# ============================================================
# TABLE 3 - FORMATTING
# ============================================================

table3 = {}

for inflation in REGIONS:

    sub = forecastResults[
        forecastResults["Inflation"] == inflation
    ]

    table3[inflation] = sub.pivot(
        index=["Period", "Model"],
        columns="Horizon",
        values=["RMSE", "RMSE Gain (%)"]
    ).round(3)

    print(f"\nTABLE 3 - {inflation.upper()}")
    print(table3[inflation].to_string())

# ============================================================
# FIGURE 1 - ACTUAL VS PREDICTED INFLATION
# ============================================================

oos = forecasts[
    forecasts["Period"] == "OOS 2019+"
].copy()

MODEL_COLORS = {
    "AR(1)": MUTED,
    "AR(1) + ISMI": LIGHT_BLUE,
    "Weighted Momentum": BLUE
}

for inflation in REGIONS:

    fig, axes = plt.subplots(
        2, 2,
        figsize=(15, 8),
        sharex=True,
        constrained_layout=True
    )

    for h, ax in zip(HORIZONS, axes.flat):

        p = oos[
            (oos["Inflation"] == inflation)
            & (oos["Horizon"] == h)
        ].sort_values("Target")

        ax.plot(
            p["Target"], p["Realised"],
            color=INK, lw=2,
            label="Actual inflation"
        )

        for name, color in MODEL_COLORS.items():

            ax.plot(
                p["Target"], p[name],
                color=color,
                lw=1.8 if name == "Weighted Momentum" else 1.2,
                ls="--" if name == "AR(1)" else "-",
                label=name
            )

        gain = forecastResults.loc[
            (forecastResults["Inflation"] == inflation)
            & (forecastResults["Period"] == "OOS 2019+")
            & (forecastResults["Horizon"] == h)
            & (forecastResults["Model"] == "Weighted Momentum"),
            "RMSE Gain (%)"
        ].iloc[0]

        ax.set_title(f"{h}-month ahead", loc="left")

        ax.text(
            0.98, 0.96,
            f"RMSE gain: {gain:+.1f}%",
            transform=ax.transAxes,
            ha="right", va="top",
            color=BLUE,
            fontweight="bold"
        )

        ax.set_ylabel("Inflation YoY (%)")
        ax.spines[["top", "right"]].set_visible(False)

    handles, labels = axes.flat[0].get_legend_handles_labels()

    fig.legend(
        handles, labels,
        loc="outside lower center",
        ncol=4, frameon=False
    )

    fig.suptitle(
        f"US {inflation.lower()} inflation — "
        "Out-of-sample forecasts",
        fontsize=16, fontweight="bold"
    )

    plt.savefig(
        OUTPUT / f"Figure 1 - {inflation}.png",
        dpi=300, bbox_inches="tight"
    )

    plt.show()

# ============================================================
# FIGURE 2 - CUMULATIVE SQUARED ERROR DIFFERENTIAL
# ============================================================

for inflation in REGIONS:

    fig, axes = plt.subplots(
        2, 2,
        figsize=(15, 8),
        sharex=True,
        constrained_layout=True
    )

    for h, ax in zip(HORIZONS, axes.flat):

        p = oos[
            (oos["Inflation"] == inflation)
            & (oos["Horizon"] == h)
        ].sort_values("Target")

        benchmarkErrors = (
            p["Realised"] - p["AR(1)"]
        )**2

        for name, color in [
            ("AR(1) + ISMI", LIGHT_BLUE),
            ("Weighted Momentum", BLUE)
        ]:

            modelErrors = (
                p["Realised"] - p[name]
            )**2

            cssed = (
                benchmarkErrors - modelErrors
            ).cumsum()

            ax.plot(
                p["Target"],
                cssed,
                color=color,
                lw=2,
                label=name
            )

        ax.axhline(0, color=INK, lw=0.8, ls="--")

        ax.set_title(f"{h}-month ahead", loc="left")
        ax.set_ylabel("Cumulative error differential (pp²)")

        ax.spines[["top", "right"]].set_visible(False)

    handles, labels = axes.flat[0].get_legend_handles_labels()

    fig.legend(
        handles, labels,
        loc="outside lower center",
        ncol=2, frameon=False
    )

    fig.suptitle(
        f"US {inflation.lower()} inflation — "
        "Cumulative forecasting gains",
        fontsize=16, fontweight="bold"
    )

    plt.savefig(
        OUTPUT / f"Figure 2 - {inflation}.png",
        dpi=300, bbox_inches="tight"
    )

    plt.show()

# ============================================================
# FIGURE 3 - RELATIVE FORECASTING PERFORMANCE
# ============================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(14, 5),
    sharey=True,
    constrained_layout=True
)

x = np.arange(len(HORIZONS))
width = 0.32

for inflation, ax in zip(REGIONS, axes):

    r = forecastResults[
        (forecastResults["Inflation"] == inflation)
        & (forecastResults["Period"] == "OOS 2019+")
    ].pivot(
        index="Horizon",
        columns="Model",
        values="RMSE Gain (%)"
    ).reindex(HORIZONS)

    bars1 = ax.bar(
        x - width / 2,
        r["AR(1) + ISMI"],
        width=width,
        color=LIGHT_BLUE,
        label="ISMI"
    )

    bars2 = ax.bar(
        x + width / 2,
        r["Weighted Momentum"],
        width=width,
        color=BLUE,
        label="ISMI × IRF(1)"
    )

    ax.bar_label(
        bars1, fmt="%.1f", padding=3, fontsize=10
    )

    ax.bar_label(
        bars2, fmt="%.1f", padding=3, fontsize=10,
        fontweight="bold"
    )

    ax.axhline(0, color=INK, lw=0.8)

    ax.set_xticks(x, [f"{h}M" for h in HORIZONS])
    ax.set_title(inflation, loc="left", fontweight="bold")
    ax.set_xlabel("Forecast horizon")

    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(y=0.18)

axes[0].set_ylabel("RMSE improvement vs AR(1) (%)")

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles, labels,
    loc="outside lower center",
    ncol=2, frameon=False
)

fig.suptitle(
    "Does persistence enhance inflation forecasts?",
    fontsize=16, fontweight="bold"
)

plt.savefig(
    OUTPUT / "Figure 3 - Relative Performance.png",
    dpi=300, bbox_inches="tight"
)

plt.show()





### Backtest

import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.optimize import minimize

assets = [
    "SPY",   # US equities
    "IEF",   # Intermediate Treasuries
    "TLT",   # Long Treasuries
    "TIP",   # Inflation-linked bonds
    "GLD",   # Gold
    "DBC",   # Commodities
    "BIL"    # Cash proxy
]

prices = yf.download(
    assets,
    start="2007-01-01",
    auto_adjust=True,
    progress=False
)["Close"]

monthlyPrices = prices.resample("ME").last()

returns = monthlyPrices.pct_change(
    fill_method=None
).dropna()

returns.index = returns.index.to_period("M")

returns = returns[assets]

# Signaux
signals = d[[
    "ISMI", "TVP-ARMA IRF(1)"
]].copy().sort_index()

signals.index = pd.to_datetime(
    signals.index
).to_period("M")

signals = signals.rename(columns={
    "TVP-ARMA IRF(1)": "IRF"
}).asfreq("M")

signals["Weighted Momentum"] = (
    signals["ISMI"] * signals["IRF"]
)

# Seuil estimé uniquement avec les observations passées
signals["Median IRF"] = (
    signals["IRF"]
    .expanding(min_periods=24)
    .median()
    .shift(1)
)

conditions = [
    (signals["ISMI"] > 0)
    & (signals["IRF"] > signals["Median IRF"]),

    (signals["ISMI"] > 0)
    & (signals["IRF"] <= signals["Median IRF"]),

    (signals["ISMI"] <= 0)
    & (signals["IRF"] > signals["Median IRF"]),

    (signals["ISMI"] <= 0)
    & (signals["IRF"] <= signals["Median IRF"])
]

regimeNames = [
    "Inflation Persistent",
    "Inflation Transitory",
    "Disinflation Persistent",
    "Disinflation Transitory"
]

signals["Regime"] = np.select(
    conditions,
    regimeNames,
    default="Unknown"
)

# Standardisation historique
for col in ["ISMI", "Weighted Momentum"]:

    mean = signals[col].expanding(
        min_periods=24
    ).mean().shift(1)

    std = signals[col].expanding(
        min_periods=24
    ).std().shift(1)

    signals[f"Z_{col}"] = (
        (signals[col] - mean) / std
    ).clip(-3, 3)

# Décalage de publication :
# à la fin du mois t, on utilise le signal de t-1.
# C'est une approximation prudente à vérifier
# avec les véritables dates de publication.

signals = signals.shift(1)

# Résultats boussole
futureReturns = returns.shift(-1)

excessReturns = futureReturns.sub(
    futureReturns["BIL"],
    axis=0
)

regimeData = excessReturns.join(
    signals["Regime"]
).dropna()

regimeData = regimeData[
    regimeData["Regime"] != "Unknown"
]

regimePerformance = (
    regimeData
    .groupby("Regime")[assets]
    .mean() * 12 * 100
)

regimeCounts = regimeData.groupby(
    "Regime"
).size()

print("Annualised mean excess returns (%)")
print(regimePerformance.round(2))

print("\nObservations per regime")
print(regimeCounts)

# Figure
import matplotlib.pyplot as plt

matrix = regimePerformance.reindex(regimeNames)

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

# Rendements espérés conditionnels
RISKY = [a for a in assets if a != "BIL"]

strategies = [
    "Unconditional",
    "Momentum",
    "Weighted Momentum",
    "Inflation Compass"
]

def expected_returns(train, current, strategy):

    Y = train[RISKY].values
    historicalMean = Y.mean(axis=0)

    if strategy == "Unconditional":
        return historicalMean

    if strategy in ["Momentum", "Weighted Momentum"]:

        col = (
            "Z_ISMI"
            if strategy == "Momentum"
            else "Z_Weighted Momentum"
        )

        X = np.column_stack([
            np.ones(len(train)),
            train[col].values
        ])

        coefficients = np.linalg.lstsq(
            X, Y, rcond=None
        )[0]

        predicted = (
            coefficients[0]
            + coefficients[1] * current[col]
        )

        # Shrinkage de la prévision conditionnelle
        return (
            0.5 * historicalMean
            + 0.5 * predicted
        )

    if strategy == "Inflation Compass":

        subset = train[
            train["Regime"] == current["Regime"]
        ]

        n = len(subset)

        if n == 0:
            return historicalMean

        regimeMean = subset[RISKY].mean().values

        # Shrinkage : 24 pseudo-observations
        weight = n / (n + 24)

        return (
            weight * regimeMean
            + (1 - weight) * historicalMean
        )


# Backtest
COST = 0.001
MAX_WEIGHT = 0.40

def optimal_weights(mu, cov, previous):

    n = len(mu)

    def objective(w):

        riskyWeights = w[:n]

        turnover = np.abs(w - previous).sum()

        expectedExcess = (
            riskyWeights @ mu
            - COST * turnover
        )

        volatility = np.sqrt(
            riskyWeights @ cov @ riskyWeights
        )

        if volatility < 1e-8:
            return 0.0

        return -expectedExcess / volatility

    bounds = (
        [(0, MAX_WEIGHT)] * n
        + [(0, 1)]
    )

    constraints = [{
        "type": "eq",
        "fun": lambda w: w.sum() - 1
    }]

    initial = np.ones(n + 1) / (n + 1)

    solution = minimize(
        objective,
        initial,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 300, "ftol": 1e-10}
    )

    if not solution.success:
        return previous.copy()

    if objective(solution.x) >= 0:
        # Pas de rendement excédentaire net attendu
        # dans cette solution : conserver du cash
        cash = np.zeros(n + 1)
        cash[-1] = 1

        # Comparer également le coût d'un passage au cash
        if (
            solution.x[:n] @ mu
            - COST * np.abs(solution.x - previous).sum()
            <= -COST * np.abs(cash - previous).sum()
        ):
            return cash

    return solution.x

# Backtest récursif
assetOrder = RISKY + ["BIL"]

data = signals[[
    "Z_ISMI",
    "Z_Weighted Momentum",
    "Regime"
]].join(
    excessReturns[RISKY]
).dropna()

data = data[
    data["Regime"] != "Unknown"
]

portfolioReturns = []
portfolioWeights = []

for strategy in strategies:

    previous = np.ones(len(assetOrder)) / len(assetOrder)

    for origin in data.index:

        if origin < pd.Period("2019-01", freq="M"):
            continue

        target = origin + 1

        if target not in returns.index:
            continue

        # Les rendements futurs associés aux anciennes
        # origines doivent déjà être connus.
        train = data.loc[data.index < origin]

        if len(train) < 60:
            continue

        current = data.loc[origin]

        mu = expected_returns(
            train, current, strategy
        )

        covarianceSample = (
            returns.loc[:origin, RISKY]
            .sub(returns.loc[:origin, "BIL"], axis=0)
            .tail(60)
        )

        cov = covarianceSample.cov().values

        cov = (
            0.9 * cov
            + 0.1 * np.diag(np.diag(cov))
        )

        w = optimal_weights(mu, cov, previous)

        realised = returns.loc[
            target, assetOrder
        ].values

        turnover = np.abs(w - previous).sum()
        costs = COST * turnover

        grossReturn = w @ realised

        # Les frais sont payés au moment du rééquilibrage
        netReturn = (1 - costs) * (1 + grossReturn) - 1

        portfolioReturns.append({
            "Strategy": strategy,
            "Date": target,
            "Return": netReturn,
            "Risk Free": returns.loc[target, "BIL"],
            "Turnover": turnover,
            "Costs": costs
        })

        portfolioWeights.append({
            "Strategy": strategy,
            "Date": target,
            **dict(zip(assetOrder, w))
        })

        # Dérive des poids entre deux rééquilibrages
        previous = (
            w * (1 + realised)
            / (1 + grossReturn)
        )

portfolioReturns = pd.DataFrame(portfolioReturns)
portfolioWeights = pd.DataFrame(portfolioWeights)

# Tableau final des performances
def performance_stats(p):

    r = p["Return"]
    rf = p["Risk Free"]

    excess = r - rf

    wealth = (1 + r).cumprod()
    peak = wealth.cummax().clip(lower=1)
    drawdown = wealth / peak - 1

    annualReturn = wealth.iloc[-1]**(
        12 / len(r)
    ) - 1

    annualVol = r.std() * np.sqrt(12)

    sharpe = (
        excess.mean() / excess.std() * np.sqrt(12)
        if excess.std() > 0
        else np.nan
    )

    return pd.Series({
        "Annual Return (%)": annualReturn * 100,
        "Annual Vol (%)": annualVol * 100,
        "Net Sharpe": sharpe,
        "Max Drawdown (%)": drawdown.min() * 100,
        "Annual Turnover (%)":
            p["Turnover"].mean() * 12 * 100,
        "Annual Trading Costs (bps)":
            p["Costs"].mean() * 12 * 10000
    })

performance = (
    portfolioReturns
    .groupby("Strategy")
    .apply(performance_stats)
)

print(performance.round(3))

# Graphiques financiers
r = portfolioReturns.pivot(
    index="Date",
    columns="Strategy",
    values="Return"
).dropna()

r.index = r.index.to_timestamp("M")

wealth = (1 + r).cumprod()
drawdown = wealth / wealth.cummax().clip(lower=1) - 1

colors = {
    "Unconditional": "#9CA3AF",
    "Momentum": "#7596B5",
    "Weighted Momentum": "#2B3A67",
    "Inflation Compass": "#B89B72"
}

fig, ax = plt.subplots(figsize=(14, 6))

for strategy in strategies:

    ax.plot(
        wealth.index,
        wealth[strategy],
        color=colors[strategy],
        lw=2,
        label=strategy
    )

ax.set_title(
    "Inflation-based asset allocation — Net performance",
    loc="left", fontweight="bold"
)

ax.set_ylabel("Portfolio value (initial capital = 1)")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)

plt.show()

fig, ax = plt.subplots(figsize=(14, 4))

for strategy in strategies:

    ax.plot(
        drawdown.index,
        drawdown[strategy] * 100,
        color=colors[strategy],
        lw=1.6,
        label=strategy
    )

ax.set_title("Portfolio drawdowns", loc="left")
ax.set_ylabel("Drawdown (%)")
ax.legend(frameon=False)

plt.show()

# Allocation dynamique de la boussole
w = portfolioWeights[
    portfolioWeights["Strategy"] == "Inflation Compass"
].set_index("Date")[assetOrder]

w.index = w.index.to_timestamp("M")

w.plot.area(
    figsize=(14, 5),
    linewidth=0,
    title="Inflation Compass — Dynamic asset allocation"
)

plt.ylabel("Portfolio weight")
plt.show()


### Markov-Switching
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

# ============================================================
# DATA
# ============================================================

data = d[["ISMI", "TVP-ARMA IRF(1)"]].copy()

data = data.rename(columns={
    "TVP-ARMA IRF(1)": "IRF"
}).sort_index()

data.index = pd.to_datetime(data.index).to_period("M")
data = data.asfreq("M")

# Ne pas traiter deux mois non consécutifs
# comme deux observations consécutives
assert not data.isna().any().any(), "Missing observations"

scaler = StandardScaler()
X = scaler.fit_transform(data)

# ============================================================
# INITIALISATION DES QUATRE REGIMES
# ============================================================

initialMeans = np.array([
    [-1, -1],   # Disinflation Transitory
    [-1,  1],   # Disinflation Persistent
    [ 1, -1],   # Inflation Transitory
    [ 1,  1]    # Inflation Persistent
])

P0 = np.full((4, 4), 0.1 / 3)
np.fill_diagonal(P0, 0.9)

# ============================================================
# MULTI-START MAXIMUM LIKELIHOOD
# ============================================================

bestModel = None
bestLL = -np.inf

for seed in range(50):

    rng = np.random.default_rng(seed)

    model = GaussianHMM(
        n_components=4,
        covariance_type="diag",
        n_iter=500,
        tol=1e-5,
        random_state=seed,
        min_covar=1e-4,
        init_params="",
        params="stmc"
    )

    model.startprob_ = np.full(4, 0.25)
    model.transmat_ = P0.copy()

    model.means_ = (
        initialMeans
        + rng.normal(0, 0.3, size=(4, 2))
    )

    model.covars_ = np.ones((4, 2))

    try:

        model.fit(X)
        ll = model.score(X)

        if np.isfinite(ll) and ll > bestLL:
            bestLL = ll
            bestModel = model

    except (ValueError, FloatingPointError):
        continue

if bestModel is None:
    raise RuntimeError("No valid HMM solution")

model = bestModel

print("Log-Likelihood:", bestLL)
print("AIC:", model.aic(X))
print("BIC:", model.bic(X))
print("Convergence:", model.monitor_.converged)

means = pd.DataFrame(
    scaler.inverse_transform(model.means_),
    columns=["Mean ISMI", "Mean IRF"]
)

means["Expected Duration"] = (
    1 / (1 - np.diag(model.transmat_))
)

means["Inflation Direction"] = np.where(
    means["Mean ISMI"] > 0,
    "Inflation",
    "Disinflation"
)

means["Persistence"] = np.where(
    means["Mean IRF"] > data["IRF"].median(),
    "Persistent",
    "Transitory"
)

means["Regime"] = (
    means["Inflation Direction"]
    + " "
    + means["Persistence"]
)

print(means.round(4))

if means["Regime"].nunique() != 4:
    print(
        "WARNING: the estimated states do not "
        "identify the four economic regimes."
    )
    
# Probabilités filtrées et lissées
from scipy.stats import multivariate_normal
from scipy.special import logsumexp

def filtered_probabilities(model, X):

    T = len(X)
    K = model.n_components

    probabilities = np.zeros((T, K))

    logLikelihood = np.column_stack([
        multivariate_normal.logpdf(
            X,
            mean=model.means_[k],
            cov=model.covars_[k]
        )
        for k in range(K)
    ])

    for t in range(T):

        if t == 0:
            prior = model.startprob_
        else:
            prior = (
                probabilities[t - 1]
                @ model.transmat_
            )

        logPosterior = (
            np.log(np.maximum(prior, 1e-300))
            + logLikelihood[t]
        )

        probabilities[t] = np.exp(
            logPosterior - logsumexp(logPosterior)
        )

    return probabilities


# Unique state identifiers
labels = [
    f"S{k}: {name}"
    for k, name in enumerate(means["Regime"])
]

# Probabilités filtrées
filtered = pd.DataFrame(
    filtered_probabilities(model, X),
    index=data.index,
    columns=labels
)

# Probabilités lissées
smoothed = pd.DataFrame(
    model.predict_proba(X),
    index=data.index,
    columns=labels
)

# Régime le plus probable
regimes = filtered.idxmax(axis=1)

# Probabilités du mois prochain
predicted = pd.DataFrame(
    filtered.values @ model.transmat_,
    index=data.index,
    columns=labels
)

print(filtered.tail())
print(predicted.tail())

# Représentations graphiques
from matplotlib.patches import Ellipse

colors = [
    "#95BED3",
    "#28678F",
    "#D9A39D",
    "#B64D4D"
]

fig, ax = plt.subplots(figsize=(11, 7))

states = filtered.values.argmax(axis=1)

scale = np.diag(scaler.scale_)

for k in range(4):

    mask = states == k

    ax.scatter(
        data.loc[mask, "ISMI"],
        data.loc[mask, "IRF"],
        color=colors[k],
        alpha=0.45,
        s=22,
        label=labels[k]
    )

    center = scaler.inverse_transform(
        model.means_[k:k+1]
    )[0]

    covariance = (
        scale @ model.covars_[k] @ scale
    )

    eigenvalues, eigenvectors = np.linalg.eigh(
        covariance
    )

    angle = np.degrees(np.arctan2(
        eigenvectors[1, 1],
        eigenvectors[0, 1]
    ))

    ellipse = Ellipse(
        xy=center,
        width=2 * np.sqrt(eigenvalues[1]),
        height=2 * np.sqrt(eigenvalues[0]),
        angle=angle,
        facecolor=colors[k],
        edgecolor=colors[k],
        alpha=0.2
    )

    ax.add_patch(ellipse)

    ax.scatter(
        *center, color=colors[k],
        marker="X", s=180,
        edgecolor="white"
    )

ax.axvline(0, color="grey", ls="--", lw=1)

ax.axhline(
    data["IRF"].median(),
    color="grey", ls="--", lw=1
)

ax.set_xlabel("Inflation Shock Momentum Index")
ax.set_ylabel("Inflation persistence — IRF(1)")

ax.set_title(
    "Probabilistic Inflation Regime Compass",
    loc="left", fontweight="bold"
)

ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.show()

# Inflation régimes monitor
fig, ax = plt.subplots(figsize=(15, 5))

ax.stackplot(
    filtered.index.to_timestamp(),
    filtered.values.T * 100,
    colors=colors,
    labels=filtered.columns,
    alpha=0.9
)

ax.set_ylim(0, 100)
ax.set_ylabel("Regime probability (%)")

ax.set_title(
    "US Inflation Regime Monitor",
    loc="left", fontweight="bold"
)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.12),
    ncol=2,
    frameon=False
)

ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.show()


# Matrices de transition
transitionMatrix = pd.DataFrame(
    model.transmat_,
    index=labels,
    columns=labels
)

print(transitionMatrix.round(3))

fig, ax = plt.subplots(figsize=(10, 7))

im = ax.imshow(
    transitionMatrix.values,
    cmap="Blues",
    vmin=0,
    vmax=1
)

ax.set_xticks(range(4), labels, rotation=30, ha="right")
ax.set_yticks(range(4), labels)

for i in range(4):
    for j in range(4):

        v = transitionMatrix.iloc[i, j]

        ax.text(
            j, i, f"{v:.1%}",
            ha="center",
            va="center",
            color="white" if v > 0.5 else "black"
        )

ax.set_xlabel("Next regime")
ax.set_ylabel("Current regime")

ax.set_title(
    "Inflation regime transition probabilities",
    loc="left", fontweight="bold"
)

plt.colorbar(im, ax=ax)
plt.tight_layout()
plt.show()