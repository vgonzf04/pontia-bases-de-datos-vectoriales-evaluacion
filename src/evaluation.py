from __future__ import annotations

from crud import generate_product_embedding, detect_duplicate
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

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
        

def get_collection_snapshot(client, collection_name: str) -> dict:
    """Recupera todos los identificadores, payloads y vectores."""

    snapshot = {}
    offset = None

    while True:

        # Recuperar los productos por lotes
        records, offset = client.scroll(
            collection_name=collection_name,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=True
        )

        # Almacenar el estado de cada producto
        for record in records:
            snapshot[str(record.id)] = {
                "payload": record.payload,
                "vector": record.vector
            }

        # Finalizar cuando no queden productos
        if offset is None:
            break

    return snapshot

def evaluate_idempotency(before: dict, after: dict) -> dict:
    """Compara dos estados de la colección."""

    # Obtener los identificadores de ambos estados
    before_ids = set(before)
    after_ids = set(after)

    # Obtener los identificadores comunes
    common_ids = before_ids & after_ids

    # Detectar cambios en los payloads
    modified_payloads = [
        record_id
        for record_id in common_ids
        if before[record_id]["payload"] != after[record_id]["payload"]
    ]

    # Detectar cambios en los embeddings
    modified_vectors = [
        record_id
        for record_id in common_ids
        if before[record_id]["vector"] != after[record_id]["vector"]
    ]

    # Comprobar si ambos estados son idénticos
    is_idempotent = before == after

    return {
        "count_before": len(before),
        "count_after": len(after),
        "added_products": len(after_ids - before_ids),
        "removed_products": len(before_ids - after_ids),
        "modified_payloads": len(modified_payloads),
        "modified_vectors": len(modified_vectors),
        "idempotency_passed": is_idempotent
    }

def retrieve_duplicate_candidates(
    products: pd.DataFrame,
    e5_model
) -> pd.DataFrame:
    """Recupera el candidato más parecido para cada propuesta de alta."""

    results = []

    for _, product in products.iterrows():

        # Generar el embedding de la propuesta de alta
        embedding = generate_product_embedding(
            product.to_dict(),
            e5_model
        )

        # Recuperar el candidato independientemente del umbral
        candidate = detect_duplicate(
            embedding=embedding,
            threshold=-1.0
        )

        # Conservar los datos originales y el candidato recuperado
        results.append({
            **product.to_dict(),
            "candidate_id": candidate["candidate_id"],
            "score": candidate["score"]
        })

    return pd.DataFrame(results)

def optimize_duplicate_threshold(
    candidates: pd.DataFrame,
    label_column: str
) -> pd.DataFrame:
    """Evalúa diferentes umbrales de detección de duplicados."""

    # Obtener las etiquetas reales (0 = nuevo, 1 = duplicado)
    y_true = candidates[label_column].astype(int).to_numpy()

    # Obtener las puntuaciones de similitud
    scores = candidates["score"].fillna(-np.inf).to_numpy()

    # Definir los umbrales que queremos evaluar
    thresholds = np.linspace(0.0, 1.0, 1001)

    results = []

    for threshold in thresholds:

        # Clasificar los productos según el umbral
        y_pred = (scores >= threshold).astype(int)

        # Obtener los valores de la matriz de confusión
        tn, fp, fn, tp = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1]
        ).ravel()

        # Calcular las métricas de evaluación
        results.append({
            "threshold": float(threshold),
            "precision": precision_score(
                y_true, y_pred, zero_division=0
            ),
            "recall": recall_score(
                y_true, y_pred, zero_division=0
            ),
            "f1": f1_score(
                y_true, y_pred, zero_division=0
            ),
            "TP": int(tp),
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn)
        })

    # Ordenar por F1, precisión y umbral
    return pd.DataFrame(results).sort_values(
        by=["f1", "precision", "threshold"],
        ascending=[False, False, False]
    ).reset_index(drop=True)

from time import perf_counter, sleep
from qdrant_client import models


def evaluate_visibility(
    client,
    collection_name: str,
    record_id: str,
    embedding: list[float],
    expected_exists: bool = True,
    expected_payload: dict | None = None,
    timeout: float = 5.0
) -> dict:
    """Evalúa la visibilidad de una operación CRUD."""

    start = perf_counter()
    attempts = 0

    id_visible = False
    vector_visible = False

    while perf_counter() - start < timeout:

        attempts += 1

        # Comprobar la visibilidad mediante lectura por ID
        records = client.retrieve(
            collection_name=collection_name,
            ids=[record_id],
            with_payload=True
        )

        # Comprobar la visibilidad mediante búsqueda vectorial
        points = client.query_points(
            collection_name=collection_name,
            query=embedding,
            limit=10,
            with_payload=True
        ).points

        # Localizar el producto entre los resultados vectoriales
        candidate = next(
            (point for point in points
             if str(point.id) == record_id),
            None
        )

        if expected_exists:

            id_visible = bool(records)
            vector_visible = candidate is not None

            # Comprobar también los metadatos esperados
            if expected_payload is not None:

                id_visible = id_visible and all(
                    records[0].payload.get(key) == value
                    for key, value in expected_payload.items()
                )

                vector_visible = vector_visible and all(
                    candidate.payload.get(key) == value
                    for key, value in expected_payload.items()
                )

        else:

            # En una eliminación, el producto no debe aparecer
            id_visible = not records
            vector_visible = candidate is None

        # Finalizar cuando ambas comprobaciones sean correctas
        if id_visible and vector_visible:
            break

        sleep(0.1)

    return {
        "record_id": record_id,
        "id_visibility": id_visible,
        "vector_visibility": vector_visible,
        "visibility_seconds": perf_counter() - start,
        "visibility_attempts": attempts,
        "visibility_passed": id_visible and vector_visible
    }

from time import perf_counter


def evaluate_latency(
    queries: pd.DataFrame,
    e5_model,
    search_function,
    repetitions: int = 20,
    warmup: int = 3
) -> dict:
    """Calcula los percentiles de latencia de búsqueda."""

    latencies = []

    # Calentar el modelo y el motor de búsqueda
    for _ in range(warmup):
        for query in queries.itertuples():
            search_function(query.query_text, e5_model)

    # Ejecutar las consultas y medir su duración
    for _ in range(repetitions):
        for query in queries.itertuples():

            start = perf_counter()

            search_function(query.query_text, e5_model)

            elapsed_ms = (perf_counter() - start) * 1000

            latencies.append(elapsed_ms)

    # Calcular las métricas de latencia
    return {
        "latency_p50_ms": float(np.percentile(latencies, 50)),
        "latency_p95_ms": float(np.percentile(latencies, 95)),
        "latency_mean_ms": float(np.mean(latencies)),
        "measurements": len(latencies),
        "repetitions": repetitions,
        "warmup": warmup
    }