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
import statsmodels.api as sm 
import os
from datetime import datetime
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
    
    # Tests de prévision, In-Sample et OOS, headline YoY depuis 2002    
    
    def ols(train, variables, cible): # AR
        beta, _, _, _ = np.linalg.lstsq(train[variables], train[cible], rcond=None)
        return beta
    
    def compareForecast(d, test="2019-01"):
        
        """Tous les modèles reposent sur les prévisions d'inflation mensuelles. Cumulées. MoM et YoY en 100 dif. log. de prix."""
        """d = Data doit comprendre : Head. Mom, Head. Yoy, Ismi, IRF(1)"""
        
        y, m, ismi, irf, ismi_pos, ismi_neg = (d[c] for c in d.columns)
        
        # On vérifie la relation comptable entre MoM et YoY ; bloquant pour poursuivre sinon 
        if ((m.rolling(12).sum() - y).abs() > 1e-5).any():
            raise ValueError("Vérifier la cohérence MoM / YoY headline.")
        
        haut = irf.ge(0.20).astype(float).where(irf.notna()) # IRF > 20% alors au moins 1/5 d'un choc (quel qu'il soit) persiste au mois suivant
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
        ar_data = pd.DataFrame(dict(const=1., m=m, lagged=m.shift(-1))).loc["2004-01":].dropna()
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
                "Regimes": x_base + ["ISMI", "positif", "haut", "interaction"],
            }
            
            # Cible future et inflation déjà acquise à la date d'origine
            acquis = m.rolling(12-h).sum() if h < 12 else 0.
            obs = base.join(signaux).assign(
                cumul=m.rolling(h).sum().shift(-h), # Cumul (obs.) \pi_{t+1} + \pi_{t+2} ... + \pi_{t+h} LHS eq. Direct
                acquis=acquis,                      # Acquis d'inflation YoY en t avec horizon h 100 Log (P_t / P_{t+h-12})
                realised=y.shift(-h),               # YoY réalisé forward-shifted pour le calcul des erreurs de prévision
                start=m                             # MoM contemporain
            ).dropna()
            
            obs = obs.loc["2004-01":]
            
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
    d = metrics[["Head. YoY", "Head. MoM", "ISMI", "TVP-ARMA IRF(1)"]].join(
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
                label=f"Year-on-year headline inflation"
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
                title=f"{periode.upper()}: Observed and {h}-step forecast YoY headline inflation",
                ylabel="%",
            )
        
            ax.legend(handles=[line_infla, line_ar, line_cumul, line_ismi, line_irf, line_regime], frameon=False)
            ax.grid(alpha=0.2)
        
            plt.tight_layout()
            plt.show()