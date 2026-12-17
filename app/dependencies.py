from functools import lru_cache

import pandas as pd

from app.config import CSV_PATH, LOUVAIN_MAX_TRACKS, LOUVAIN_K_NEIGHBORS
from app.structures.segment_tree import ValenceSegmentTree
from app.structures.louvain import LouvainRecommender
from app.structures.hashmap import SongDatabase
from app.structures.iqr import IQRAnalyzer


@lru_cache(maxsize=1)
def load_df() -> pd.DataFrame:
    df = pd.read_csv(CSV_PATH)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    return df


@lru_cache(maxsize=1)
def get_df_segmenttree() -> ValenceSegmentTree:
    return ValenceSegmentTree(load_df())


@lru_cache(maxsize=1)
def get_df_louvain() -> LouvainRecommender:
    return LouvainRecommender(
        load_df(), max_tracks=LOUVAIN_MAX_TRACKS, k=LOUVAIN_K_NEIGHBORS
    )


@lru_cache(maxsize=1)
def get_df_hashmap() -> SongDatabase:
    return SongDatabase(load_df())


@lru_cache(maxsize=1)
def get_iqr_analyzer() -> IQRAnalyzer:
    return IQRAnalyzer(load_df())