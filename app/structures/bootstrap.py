from functools import lru_cache
import numpy as np
import pandas as pd


def bootstrap(values, repeats=1000, statistic=np.mean, seed=42):
    rng = np.random.default_rng(seed)
    n = len(values)
    results = []

    for _ in range(repeats):
        sample = rng.choice(values, size=n, replace=True)
        results.append(statistic(sample))

    return np.array(results)


def calculate_genre_stats(df: pd.DataFrame) -> dict:
    clean_df = df[["artists", "track_genre"]].dropna().copy()

    clean_df["artists"] = clean_df["artists"].str.split(";")
    clean_df = clean_df.explode("artists")
    clean_df["artists"] = clean_df["artists"].str.strip()

    genres_per_artist = clean_df.groupby("artists")["track_genre"].nunique()
    x = genres_per_artist.to_numpy()

    boot = bootstrap(x, repeats=1000, statistic=np.mean, seed=42)
    observed = float(np.mean(x))
    low, high = np.percentile(boot, [2.5, 97.5])

    total_artists = len(genres_per_artist)
    percents = [
        round(float((genres_per_artist == 1).sum() / total_artists * 100), 1),
        round(float((genres_per_artist == 2).sum() / total_artists * 100), 1),
        round(float((genres_per_artist == 3).sum() / total_artists * 100), 1),
        round(float((genres_per_artist == 4).sum() / total_artists * 100), 1),
        round(float((genres_per_artist >= 5).sum() / total_artists * 100), 1),
    ]

    y_values, borders = np.histogram(boot, bins=12)
    x_values = [
        f"{(borders[i] + borders[i + 1]) / 2:.3f}" for i in range(len(y_values))
    ]

    return {
        "total_artists": total_artists,
        "mean": round(observed, 3),
        "median": int(np.median(x)),
        "max_genres": int(np.max(x)),
        "low": round(float(low), 3),
        "high": round(float(high), 3),
        "percents": percents,
        "x_values": x_values,
        "y_values": y_values.tolist(),
    }


@lru_cache(maxsize=1)
def get_cached_genre_stats(csv_path: str) -> dict:
    df = pd.read_csv(csv_path, usecols=["artists", "track_genre"])
    return calculate_genre_stats(df)
