from __future__ import annotations

import pandas as pd
import numpy as np
from sklearn.model_selection import ParameterGrid
from sklearn.feature_extraction.text import CountVectorizer

from evaluation import evaluate_queries
from config import PRODUCTS



def evaluate_bm25_with_param_grid(grid: ParameterGrid, queries) -> []:
    """"""
    results = []
    for i, params in enumerate(grid, start=1):
        bm25_vectorizer = CountVectorizer(
            lowercase = True,
            strip_accents = "unicode",
            **params,
        )
        
        # genera matriz dispersa de frecuencias de palabras
        bm25_count_matrix = bm25_vectorizer.fit_transform(
            PRODUCTS["searchable_text"]
        ).tocsr() # formato comprimido csr
        
        config_id = str(i)
        results = evaluate_queries(queries, bm25_vectorizer, bm25_scores, "BM25 (ParameterGrid)", results=results, matrix=bm25_count_matrix, config_id=config_id, params=params)
        
    return results 



def bm25_scores(
    query_text: str,
    matrix,
    vectorizer,
    *,
    k1: float = 1.5, # saturación de frecuencias
    b: float = 0.75, # influencia de longitud
) -> np.ndarray:
    """"""

    # calcula número de términos de cada producto
    bm25_document_lengths = np.asarray(
        matrix.sum(axis=1)
    ).ravel()        
    # longitud media de textos
    bm25_average_document_length = bm25_document_lengths.mean()
        
    # en cuántos products aparece cada palabra
    bm25_document_frequency = np.asarray(
        (matrix > 0).sum(axis=0)
    ).ravel()
        
    # importancia de cada palabra según rareza
    bm25_idf = np.log1p(
        (matrix.shape[0] - bm25_document_frequency + 0.5)
        / (bm25_document_frequency + 0.5)
    )

    # vectoriza la consulta
    query_counts = vectorizer.transform([query_text])
    # calcula factor de normalización
    length_normalizer = 1 - b + b * (
        bm25_document_lengths / bm25_average_document_length
    )
    # a cero scores de todos products
    scores = np.zeros(matrix.shape[0], dtype=np.float64)

    for term_index in query_counts.indices:
        # apariciones del término en cada product
        term_frequency = matrix[:, term_index].toarray().ravel()
        # numerador de bm25
        numerator = term_frequency * (k1 + 1)
        # denominador ajustando freq y long
        denominator = term_frequency + k1 * length_normalizer
        # acumula score del término en cada producto
        scores += bm25_idf[term_index] * numerator / denominator

    return scores