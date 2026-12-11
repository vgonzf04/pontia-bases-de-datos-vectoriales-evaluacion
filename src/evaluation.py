from __future__ import annotations

import pandas as pd
import numpy as np

from config import (
    TOP_K,
    ESCI_GAINS,
    PRODUCTS,
    JUDGMENTS

)

def top_products(
    scores: np.ndarray,
    limit: int = TOP_K,
    query_id: int | None = None,
) -> pd.DataFrame:
    """"""
    # obtiene top 10 índices
    top_indices = np.argsort(-scores, kind="stable")[:limit]
    # selecciona top 10 índices y sus columnas de interés
    result = PRODUCTS.iloc[top_indices][
        ["product_id", "title", "brand"]
    ].copy()
    # añade score a cada product
    result["score"] = scores[top_indices]
    
    if query_id is not None:
        # obtiene relevancias de cada esa consulta
        query_labels = JUDGMENTS.loc[
            JUDGMENTS["query_id"] == query_id,
            ["product_id", "esci_label"],
        ]
        # cruza products con sus relevancias
        result = result.merge(query_labels, on="product_id", how="left")
    return result

def select_best_config(results: pd.DataFrame):
    """"""
    # Agrupa por configuración y calcula las métricas medias
    summary = results.groupby("config_id").mean(numeric_only=True)

    # Elimina el identificador de consulta de las medias
    summary = summary.drop(columns="query_id", errors="ignore")

    # Renombra la media de RR como MRR
    summary = summary.rename(columns={"RR@10": "MRR@10"})

    # Recupera los hiperparámetros de cada configuración
    summary["params"] = results.groupby("config_id")["params"].first()

    # Ordena las configuraciones de mejor a peor
    summary = summary.sort_values("nDCG@10", ascending=False)

    return summary

def esci_ndcg_at_k(
    labels: pd.Series,
    ranked_labels: np.ndarray,
    k: int = TOP_K,
) -> float:
    """Métrica nDCG@k"""
    relevance = ESCI_GAINS
    # relevancias de los productos recuperados
    gains = np.array([relevance[label] for label in ranked_labels[:k]])
    # ranking ideal de relevancias
    ideal_gains = sorted(
        [relevance[label] for label in labels],
        reverse=True
    )[:k]

    # calcular DCG e IDCG
    dcg = np.sum(
        gains / np.log2(np.arange(2, len(gains) + 2))
    )

    idcg = np.sum(
        ideal_gains / np.log2(np.arange(2, len(ideal_gains) + 2))
    )

    return dcg / idcg if idcg > 0 else 0.0

def esci_recall_at_k(
    labels: pd.Series,
    ranked_labels: np.ndarray,
    k: int = TOP_K,
) -> float:
    """Métrica Recall@k"""
    relevant = {"E", "S"}
    # Total de productos relevantes del catálogo
    relevant_total = sum(label in relevant for label in labels)
    # Productos relevantes recuperados
    relevant_retrieved = sum(
        label in relevant for label in ranked_labels[:k]
    )
    if relevant_total == 0:
        return 0.0, 0, k
    return relevant_retrieved / relevant_total, relevant_total, k

def esci_rr_at_k(
    ranked_labels: pd.Series,
    k: int = TOP_K,
) -> float:
    """Métrica RR@k"""
    relevant = {"E", "S"}

    for rank, label in enumerate(ranked_labels[:k], start=1):
        if label in relevant:
            return 1.0 / rank

    return 0.0

def ann_recall_at_k(exact_ids: list, ann_ids: list, k: int = TOP_K) -> float:
    """Calcula la fidelidad de la búsqueda aproximada."""

    # Obtener los identificadores de ambos rankings
    exact = set(exact_ids[:k])
    approximate = set(ann_ids[:k])

    # Calcular la proporción de resultados coincidentes
    return len(exact & approximate) / len(exact) if exact else 0.0

def evaluate_queries(
    queries: pd.DataFrame,
    vectorizer,
    scores_function,
    method: str,
    returns_ranking: bool = False,
    k: int = TOP_K,
    results: pd.DataFrame | None = None,
    matrix = None,
    config_id: str | None = None,
    params = None,
    exact_rankings: dict | None = None
) -> []:
    """Evalua todas las queries y devuelve df con scores"""
    if results is None:
        results = []
    for query in queries.itertuples():
        if matrix is None:
            search_results = scores_function(query.query_text, vectorizer)
        else:
            search_results = scores_function(query.query_text, matrix, vectorizer)
        # relevancias de la consulta
        query_labels = JUDGMENTS.loc[
            JUDGMENTS["query_id"] == query.query_id,
            ["product_id", "esci_label"]
        ]
        
        # alinear relevancias y productos
        labels = PRODUCTS["product_id"].map(
            query_labels.set_index("product_id")["esci_label"]
        )
        # a los NaN asignamos I
        labels = labels.fillna("I")

        if returns_ranking:
            labels_by_id = query_labels.set_index("product_id")["esci_label"].to_dict()
        
            ranked_labels = [
                labels_by_id.get(item["product_id"], "I")
                for item in search_results
            ]
        else:
            indices = np.argsort(-search_results, kind="stable")[:k]
            ranked_labels = labels.to_numpy()[indices]

        # métricas
        ndcg = esci_ndcg_at_k(labels, ranked_labels, k=k)
        rr = esci_rr_at_k(ranked_labels, k=k)
        recall, total_relevant, k = esci_recall_at_k(labels, ranked_labels, k=k)

        # Calcular la fidelidad ANN si disponemos del ranking exacto
        ann_recall = None
        
        if exact_rankings is not None and returns_ranking:
        
            # Identificadores recuperados mediante Qdrant
            ann_ids = [
                item["product_id"] for item in search_results
            ]
        
            # Identificadores recuperados mediante FAISS
            exact_ids = exact_rankings[query.query_id]
        
            # Calcular la coincidencia entre ambos rankings
            ann_recall = ann_recall_at_k(exact_ids, ann_ids, k=k)

        results.extend([
            {
                "query_id": query.query_id,
                "config_id": config_id,
                "params": params,
                "method": method,
                "nDCG@10": ndcg,
                "RR@10": rr,
                "Recall@10": recall,
                "Recall@10 normalizado": (
                    recall / (min(k, total_relevant) / total_relevant)
                    if total_relevant > 0 else 0.0
                ),
                "ANN Recall@10": ann_recall,
            }
        ])

    return results
        