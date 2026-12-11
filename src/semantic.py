from __future__ import annotations

import pandas as pd
import numpy as np
from time import sleep, perf_counter

from evaluation import (
    esci_ndcg_at_k,
    esci_rr_at_k,
    esci_recall_at_k

)
import qdrant_client
from qdrant_client import QdrantClient, models
from database import client


from config import (
    QDRANT_URL,
    HNSW_EF,
    TOP_K,
    BATCH_SIZE,
    PRODUCTS,
    JUDGMENTS,
    RESOURCE_NAME
)


def semantic_search(query: str, index, e5_model, n: int = TOP_K) -> []:
    """"""
    # embedding de consulta
    e5_query_embedding = e5_model.encode(
        ["query: " + query],
        normalize_embeddings=True
    )

    n = min(n, index.ntotal)

    if n <= 0:
        return []
        
    # recuperar n productos más similares
    scores, indices = index.search(e5_query_embedding, n)

    return PRODUCTS.iloc[indices[0]].to_dict(orient="records")

def semantic_scores(query: str, index, e5_model) -> np.ndarray:
    """Devuelve los scores de todos los productos en el orden del catálogo."""

    if index.ntotal == 0:
        return np.array([], dtype=np.float32)
    # Generar embedding de la consulta
    e5_query_embedding = e5_model.encode(
        ["query: " + query],
        normalize_embeddings=True
    )

    # Recuperar todos los productos del índice
    scores, indices = index.search(e5_query_embedding, index.ntotal)

    # Reordenar los scores según la posición original del producto
    ordered_scores = np.zeros(index.ntotal, dtype=np.float32)
    ordered_scores[indices[0]] = scores[0]

    return ordered_scores

def evaluate_semantic_search(
    queries: pd.DataFrame,
    scores_function,
    index,
    method: str,
    e5_model,
    k: int = TOP_K,
    results: list | None = None,
    returns_ranking: bool = False,
    exact_rankings: dict | None = None
) -> list[dict]:
    """Evalúa la búsqueda semántica y, opcionalmente, la fidelidad ANN."""

    # Inicializar la lista de resultados
    if results is None:
        results = []

    for query in queries.itertuples():

        # Ejecutar la búsqueda semántica
        search_results = scores_function(
            query.query_text, index, e5_model
        )

        # Obtener los juicios de relevancia de la consulta
        query_labels = JUDGMENTS.loc[
            JUDGMENTS["query_id"] == query.query_id,
            ["product_id", "esci_label"]
        ]

        # Crear el mapeo product_id -> etiqueta ESCI
        labels_by_id = query_labels.set_index(
            "product_id"
        )["esci_label"]

        # Alinear las etiquetas con los productos del catálogo
        labels = PRODUCTS["product_id"].map(labels_by_id).fillna("I")

        # Obtener las etiquetas del ranking recuperado
        if returns_ranking:

            # Qdrant: recuperar las etiquetas mediante los IDs
            ranked_labels = [
                labels_by_id.get(item["product_id"], "I")
                for item in search_results[:k]
            ]

        else:

            # FAISS: ordenar los productos por puntuación
            indices = np.argsort(-search_results, kind="stable")[:k]

            # Recuperar las etiquetas en el mismo orden
            ranked_labels = labels.to_numpy()[indices]

        # Calcular las métricas de relevancia
        ndcg = esci_ndcg_at_k(labels, ranked_labels, k=k)
        rr = esci_rr_at_k(ranked_labels, k=k)

        recall, total_relevant, _ = esci_recall_at_k(
            labels, ranked_labels, k=k
        )

        # Calcular la fidelidad ANN si existe un ranking exacto
        ann_recall = None

        if exact_rankings is not None and returns_ranking:

            # Identificadores recuperados por Qdrant
            ann_ids = [
                item["product_id"] for item in search_results[:k]
            ]

            # Identificadores recuperados por FAISS
            exact_ids = exact_rankings[query.query_id]

            # Comparar ambos rankings
            ann_recall = ann_recall_at_k(exact_ids, ann_ids, k=k)

        # Almacenar las métricas de la consulta
        results.append({
            "query_id": query.query_id,
            "method": method,
            f"nDCG@{k}": ndcg,
            f"RR@{k}": rr,
            f"Recall@{k}": recall,
            f"Recall@{k} normalizado": (
                recall / (min(k, total_relevant) / total_relevant)
                if total_relevant > 0 else 0.0
            ),
            f"ANN Recall@{k}": ann_recall
        })

    return results

# preparamos los datos para la ingesta
def prepare_qdrant_points(embeddings) -> []:
    """"""
    assert len(PRODUCTS) == len(embeddings)
    assert PRODUCTS["product_id"].is_unique
    points = []
    for i, product in enumerate(PRODUCTS.itertuples()):
        payload = {
            key: None if pd.isna(value) else value
            for key, value in {
                "record_id": product.record_id,
                "product_id": product.product_id,
                "title": product.title,
                "brand": product.brand,
                "color": product.color,
                "locale": product.locale,
                "text": product.text,
                "catalog_version": product.catalog_version,
                "active": product.active
            }.items()
        }
        
        points.append(
            models.PointStruct(
                id=product.record_id,
                vector=embeddings[i].tolist(),
                payload=payload
            )
        )
    return points 
    
def iter_record_batches(
    points: list[models.PointStruct], batch_size: int = BATCH_SIZE
) -> Iterator[list[models.PointStruct]]:
    """"""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    for start in range(0, len(points), batch_size):
        yield points[start:start + batch_size]

## RESULTADOS DE LA BÚSQUEDA
def qdrant_search(query_vector, *, hnsw_ef: int = HNSW_EF, k: int = TOP_K, brand: str | None = None) -> []:
    """"""
    result_filter = None
    if brand:
        # filtrado por marca
        result_filter = models.Filter(
            must=[models.FieldCondition(key="brand", match=models.MatchValue(value=brand))]
        )
        
    response = client.query_points(
        collection_name=RESOURCE_NAME,
        query=np.asarray(query_vector, dtype=np.float32).ravel().tolist(),
        query_filter=result_filter,
        search_params=models.SearchParams(hnsw_ef=hnsw_ef, exact=False),
        limit=k,
        with_payload=True,
    ).points
    return [
        (
            {
                "record_id": str(item.id),
                "product_id": item.payload["product_id"],
                "title": item.payload["title"],
                "brand": item.payload.get("brand"),
                "native_score": float(item.score),
                "score_kind": "similarity",
                "higher_is_better": True,
                "rank": rank,
            }
        )
        for rank, item in enumerate(response, start=1)
    ]


def qdrant_query_search(
    query: str,
    model,
    k: int = TOP_K,
    hnsw_ef: int = HNSW_EF,
    brand: str | None = None
) -> list[dict]:
    """Genera el embedding y realiza una búsqueda con filtro opcional."""

    # Generar el embedding de la consulta
    query_vector = model.encode(
        ["query: " + query],
        normalize_embeddings=True
    )

    # Recuperar los productos aplicando el filtro de marca
    return qdrant_search(
        query_vector,
        k=k,
        hnsw_ef=hnsw_ef,
        brand=brand
    )
    



def wait_for_indexing(timeout: int = 120) -> None:
    """Espera a que finalice la indexación de Qdrant."""

    start = perf_counter()

    while perf_counter() - start < timeout:

        # Obtener el estado actual de la colección
        info = client.get_collection(RESOURCE_NAME)

        # Comprobar que la optimización ha terminado
        if (
            info.status == models.CollectionStatus.GREEN
            and info.indexed_vectors_count >= len(PRODUCTS)
        ):
            return

        # Esperar antes de comprobar nuevamente
        sleep(1)

    raise TimeoutError("La indexación no ha finalizado")

def evaluate_filtered_queries(
    queries,
    e5_model,
    k: int = TOP_K
) -> list[dict]:
    """Comprueba el cumplimiento del filtro de marca."""

    results = []

    for query in queries.itertuples():

        # Ejecutar la búsqueda con filtro de marca
        retrieved = qdrant_query_search(
            query.query_text,
            e5_model,
            k=k,
            brand=query.filter_value
        )

        # Contar los productos que incumplen el filtro
        violations = sum(
            item["brand"] != query.filter_value
            for item in retrieved
        )

        # Almacenar los resultados de la comprobación
        results.append({
            "workload_id": query.workload_id,
            "query": query.query_text,
            "brand": query.filter_value,
            "retrieved_count": len(retrieved),
            "violations": violations,
            "filter_passed": violations == 0
        })

    return results