"""Public IoT and forecasting benchmarks that are not used for training, read as distributed."""

import os, glob, gzip, numpy as np, pandas as pd
from .config import DATA


def _num(df):
    return {
        c: pd.to_numeric(df[c], errors="coerce").values.astype(float)
        for c in df.columns
        if pd.to_numeric(df[c], errors="coerce").notna().mean() > 0.5
    }


def load():
    """{dataset: (sampling interval, {column: values})}"""
    D = {}
    X = DATA + "x/"
    a = pd.read_csv(X + "appliances/energydata_complete.csv")
    D["Appliances"] = ("10 min", _num(a.drop(columns=["date"])))
    w = pd.read_csv(DATA + "weather.csv", encoding="latin1")
    w = w.replace(-9999, np.nan)
    D["Weather"] = ("10 min", _num(w.drop(columns=["date"])))
    for n, f, t in (("ETTm1", "ETTm1.csv", "15 min"), ("ETTm2", "ETTm2.csv", "15 min")):
        D[n] = (t, _num(pd.read_csv(DATA + f).drop(columns=["date"])))
    D["Exchange"] = ("1 day", _num(pd.read_csv(DATA + "exchange.csv").drop(columns=["date"])))
    t = pd.read_csv(DATA + "ltsf_traffic.csv", nrows=12000).drop(columns=["date"])
    D["Traffic"] = ("1 h", _num(t.iloc[:, ::72]))
    m = pd.read_csv(DATA + "metrla.csv", index_col=0).replace(0, np.nan)
    D["METR-LA"] = ("5 min", _num(m.iloc[:, ::17]))
    t = pd.read_csv(glob.glob(X + "tetouan/*.csv")[0])
    D["Tetouan"] = ("10 min", _num(t.drop(columns=["DateTime"])))
    L = [open(f).read().splitlines() for f in sorted(glob.glob(X + "sml/*.txt"))]
    hd = [h.split(":", 1)[1] for h in L[0][0].replace("#", "").split()]
    r = np.array(
        [[np.nan if ("/" in v or ":" in v) else float(v) for v in s.split()] for s in L[0][1:] if s.strip()], float
    )
    D["SML2010"] = ("15 min", {hd[i]: r[:, i] for i in range(2, r.shape[1] - 1)})
    o = pd.read_csv(X + "occupancy/datatest2.txt")
    D["Occupancy"] = ("1 min", _num(o[["Temperature", "Humidity", "Light", "CO2", "HumidityRatio"]]))
    q = pd.read_csv(X + "airq/AirQualityUCI.csv", sep=";", decimal=",").iloc[:, 2:15].replace(-200, np.nan)
    D["Air Quality"] = ("1 h", _num(q))
    s = pd.read_csv(X + "seoul/SeoulBikeData.csv", encoding="latin1")
    D["Seoul Bike"] = ("1 h", _num(s.drop(columns=["Date", "Hour", "Seasons", "Holiday", "Functioning Day"])))
    g = pd.read_csv(glob.glob(X + "metro/*.csv.gz")[0]).drop_duplicates("date_time")
    D["Metro Traffic"] = ("1 h", _num(g[["temp", "clouds_all", "traffic_volume"]]))
    b = pd.read_csv(X + "bjpm25/PRSA_data_2010.1.1-2014.12.31.csv")
    D["Beijing PM2.5"] = ("1 h", _num(b[["pm2.5", "DEWP", "TEMP", "PRES", "Iws"]]))
    h = pd.read_csv(X + "house/household_power_consumption.txt", sep=";", na_values="?", low_memory=False, nrows=600000)
    D["Household"] = ("1 min", _num(h.drop(columns=["Date", "Time"])))
    z = pd.read_csv(X + "steel/Steel_industry_data.csv", encoding="utf-8-sig")
    D["Steel"] = ("15 min", _num(z.iloc[:, 1:7]))
    k = pd.read_csv(X + "bike/hour.csv")
    D["Bike Sharing"] = ("1 h", _num(k[["temp", "atemp", "hum", "windspeed", "cnt"]]))
    p = (
        pd.read_csv(X + "pamap2/PAMAP2_Dataset/Protocol/subject101.dat", sep=r"\s+", header=None)
        if os.path.exists(X + "pamap2/PAMAP2_Dataset/Protocol/subject101.dat")
        else None
    )
    if p is not None:
        D["PAMAP2"] = (
            "0.01 s",
            {
                n: p[i].values.astype(float)
                for n, i in (
                    ("heart rate", 2),
                    ("hand temp", 3),
                    ("hand acc x", 4),
                    ("hand acc y", 5),
                    ("hand gyr x", 10),
                    ("hand mag x", 13),
                    ("chest temp", 20),
                    ("chest acc x", 21),
                    ("ankle temp", 37),
                    ("ankle acc x", 38),
                )
            },
        )
    return D
