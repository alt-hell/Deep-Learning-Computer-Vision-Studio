import os
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA

MELBOURNE_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/daily-min-temperatures.csv"
MELBOURNE_CACHE = os.path.join("outputs", "daily-min-temperatures.csv")


def load_wine_bundle():
    """Return Wine dataframe, splits, scaler fit on train only, and 2D PCA projection."""
    wine = load_wine(as_frame=True)
    df = wine.frame.copy()
    feature_names = list(wine.feature_names)
    target_names = list(wine.target_names)

    X = df[feature_names].values
    y = df["target"].values

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, np.arange(len(df)), test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    X_all_s = scaler.transform(X)

    pca = PCA(n_components=2, random_state=42)
    pca.fit(X_train_s)
    coords = pca.transform(X_all_s)

    return {
        "df": df,
        "feature_names": feature_names,
        "target_names": target_names,
        "X_train": X_train,
        "X_test": X_test,
        "X_train_s": X_train_s,
        "X_test_s": X_test_s,
        "y_train": y_train,
        "y_test": y_test,
        "idx_train": idx_train,
        "idx_test": idx_test,
        "scaler": scaler,
        "pca": pca,
        "pca_coords": coords,
    }


def load_melbourne_bundle(look_back: int = 30):
    """Load Melbourne Daily Minimum Temperatures with local cache and chronological 80/20 split."""
    os.makedirs("outputs", exist_ok=True)
    if os.path.exists(MELBOURNE_CACHE):
        df = pd.read_csv(MELBOURNE_CACHE, parse_dates=["Date"])
    else:
        df = pd.read_csv(MELBOURNE_URL, parse_dates=["Date"])
        df.to_csv(MELBOURNE_CACHE, index=False)

    df["Temp"] = pd.to_numeric(df["Temp"], errors="coerce").interpolate()
    temps = df["Temp"].values.reshape(-1, 1)
    dates = df["Date"].values

    split_idx = int(len(temps) * 0.8)
    train_raw = temps[:split_idx]
    test_raw = temps[split_idx:]

    scaler = MinMaxScaler()
    train_s = scaler.fit_transform(train_raw)
    test_s = scaler.transform(test_raw)

    doy = df["Date"].dt.dayofyear.values
    sin_doy = np.sin(2 * np.pi * doy / 365.25).reshape(-1, 1)
    cos_doy = np.cos(2 * np.pi * doy / 365.25).reshape(-1, 1)

    train_mv = np.hstack([train_s, sin_doy[:split_idx], cos_doy[:split_idx]])
    test_mv = np.hstack([test_s, sin_doy[split_idx:], cos_doy[split_idx:]])

    def make_uni(series):
        Xs, ys = [], []
        for i in range(len(series) - look_back):
            Xs.append(series[i : i + look_back, 0])
            ys.append(series[i + look_back, 0])
        return np.array(Xs).reshape(-1, look_back, 1), np.array(ys)

    def make_mv(feat, target):
        Xs, ys = [], []
        for i in range(len(feat) - look_back):
            Xs.append(feat[i : i + look_back])
            ys.append(target[i + look_back, 0])
        return np.array(Xs), np.array(ys)

    X_tr_u, y_tr_u = make_uni(train_s)
    X_te_u, y_te_u = make_uni(test_s)
    X_tr_mv, y_tr_mv = make_mv(train_mv, train_s)
    X_te_mv, y_te_mv = make_mv(test_mv, test_s)

    test_dates = df["Date"].iloc[split_idx + look_back :].reset_index(drop=True)
    y_test_c = scaler.inverse_transform(y_te_u.reshape(-1, 1)).ravel()
    naive_c = scaler.inverse_transform(X_te_u[:, -1, 0].reshape(-1, 1)).ravel()

    return {
        "df": df,
        "scaler": scaler,
        "split_idx": split_idx,
        "look_back": look_back,
        "X_train_uni": X_tr_u,
        "y_train_uni": y_tr_u,
        "X_test_uni": X_te_u,
        "y_test_uni": y_te_u,
        "X_train_mv": X_tr_mv,
        "X_test_mv": X_te_mv,
        "test_dates": test_dates,
        "y_test_c": y_test_c,
        "naive_c": naive_c,
    }


INDIA_PARAGRAPHS = {
    "ISRO": (
        "The Indian Space Research Organisation (ISRO) is the national space agency of India, "
        "headquartered in Bengaluru, Karnataka. Founded in 1969 by Vikram Sarabhai, ISRO operates "
        "under the Department of Space. Its notable missions include Chandrayaan-3, which achieved "
        "the first soft landing near the lunar south pole in August 2023, and the Mars Orbiter Mission."
    ),
    "Taj Mahal": (
        "The Taj Mahal is an ivory-white marble mausoleum on the right bank of the river Yamuna "
        "in Agra, Uttar Pradesh. It was commissioned in 1632 by the Mughal emperor Shah Jahan to "
        "house the tomb of his favourite wife, Mumtaz Mahal. Designed by architect Ustad Ahmad Lahori, "
        "it was designated a UNESCO World Heritage Site in 1983."
    ),
    "Indian Railways": (
        "Indian Railways is a statutory body under the Ministry of Railways that operates India's "
        "national railway system. Established in 1853 with the first passenger train running between "
        "Mumbai and Thane, it manages the fourth-largest national railway network in the world by size. "
        "Over 20 million passengers travel on Indian Railways trains every day."
    ),
    "UPI": (
        "Unified Payments Interface (UPI) is an instant real-time payment system developed by the "
        "National Payments Corporation of India (NPCI) in 2016. It facilitates inter-bank peer-to-peer "
        "and person-to-merchant transactions directly through mobile phones. Regulated by the Reserve "
        "Bank of India, UPI processes billions of digital transactions every month."
    ),
    "Mumbai": (
        "Mumbai, formerly known as Bombay, is the capital city of the Indian state of Maharashtra. "
        "Built across a historic archipelago on India's western Konkan coast, it is the country's "
        "financial and entertainment hub, home to the Bombay Stock Exchange and Bollywood. "
        "The city's Chhatrapati Shivaji Maharaj Terminus is a famous Victorian Gothic railway station."
    ),
}

QA_BENCHMARK_ITEMS = [
    ("ISRO", "In which year was ISRO founded?", "1969"),
    ("ISRO", "ISRO ka headquarters kahan hai?", "Bengaluru"),
    ("Taj Mahal", "Which Mughal emperor commissioned the Taj Mahal?", "Shah Jahan"),
    ("Taj Mahal", "How many tourists visit the Taj Mahal each year?", "UNANSWERABLE"),
    ("Indian Railways", "Between which two places did India's first passenger train run?", "Mumbai and Thane"),
    ("Indian Railways", "How many passengers travel on Indian Railways every day?", "Over 20 million"),
    ("UPI", "Which organisation developed UPI?", "National Payments Corporation of India"),
    ("UPI", "Who regulates the UPI payment system?", "Reserve Bank of India"),
    ("Mumbai", "What was Mumbai formerly known as?", "Bombay"),
    ("Mumbai", "Which state has Mumbai as its capital city?", "Maharashtra"),
]

MASKED_EXAMPLES = [
    "The capital of India is [MASK].",
    "The Taj Mahal is located in [MASK].",
    "The national space agency of India is called [MASK].",
    "Mumbai is the financial capital of [MASK].",
    "A popular festival celebrated across India is [MASK].",
]

GEN_PROMPTS = [
    "India is a country where",
    "Deep learning is",
    "Artificial intelligence in education will",
]
