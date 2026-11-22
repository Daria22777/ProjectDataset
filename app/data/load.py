from pathlib import Path
import pandas as pd
from functools import lru_cache

from app.hashmap import DataSetHashMap
from app.segmenttree import SegmentTreeIndex
from app.louvain import Louvain, Data

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
CSV_PATH = ROOT_DIR / "train.csv"

@lru_cache(maxsize=1)
def get_df() -> pd.DataFrame:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV не найден: {CSV_PATH}")
    return pd.read_csv(CSV_PATH)

@lru_cache(maxsize=1)
def get_df_hashmap() -> DataSetHashMap:
    return DataSetHashMap(get_df())

@lru_cache(maxsize=1)
def get_df_segmenttree() -> SegmentTreeIndex:
    columns = ["track_id", "track_name", "artists", "acousticness", "valence"]
    df = get_df()[columns].dropna(subset=["track_id", "acousticness", "valence"])
    df = df.drop_duplicates(subset=["track_id"])

    return SegmentTreeIndex(df)

@lru_cache(maxsize=1)
def get_df_louvain() -> Louvain:
    prepared_data = Data(get_df())
    return Louvain(prepared_data)