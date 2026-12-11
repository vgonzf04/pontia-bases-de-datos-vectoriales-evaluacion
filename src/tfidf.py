from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import ParameterGrid

from evaluation import evaluate_queries

from config import PRODUCTS

def evaluate_tfidf_with_param_grid(grid: ParameterGrid, queries) -> []:
    """"""
    results = []
    for i, params in enumerate(grid, start=1):
        tfidf_vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            norm="l2",
            **params
        )
        
        tfidf_matrix = tfidf_vectorizer.fit_transform(
            PRODUCTS["searchable_text"]
        )
        config_id = str(i)
        results = evaluate_queries(queries, tfidf_vectorizer, tfidf_scores, "TF-IDF (ParameterGrid)", results=results, matrix=tfidf_matrix, config_id=config_id, params=params)

    return results 

def tfidf_scores(query_text: str, tfidf_matrix, tfidf_vectorizer) -> float:
    """"""
    query_text_vectorized = tfidf_vectorizer.transform([query_text])
    return (tfidf_matrix @ query_text_vectorized.T).toarray().ravel()

