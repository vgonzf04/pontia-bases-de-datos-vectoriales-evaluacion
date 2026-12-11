from __future__ import annotations

import pandas as pd
from qdrant_client import models

from config import (
    RESOURCE_NAME,
    HNSW_EF,
    PRODUCT_COLUMNS,
    compose_product_text
)

from database import client

def clean_payload(payload: dict) -> dict:
    """Normaliza los valores del payload para almacenarlos en Qdrant."""

    cleaned = {}

    for key, value in payload.items():

        # Sustituir los valores nulos por None
        if pd.isna(value):
            cleaned[key] = None

        # Convertir tipos NumPy a tipos nativos de Python
        elif hasattr(value, "item"):
            cleaned[key] = value.item()

        else:
            cleaned[key] = value

    return cleaned


def generate_product_embedding(
    payload: dict,
    e5_model
) -> list[float]:
    """Genera un embedding utilizando la representación del catálogo."""

    # Construir el mismo texto utilizado durante la ingesta
    searchable_text = compose_product_text(pd.Series(payload))

    # Generar y normalizar el embedding
    embedding = e5_model.encode(
        "passage: " + searchable_text,
        normalize_embeddings=True
    )

    return embedding.tolist()


def get_product(record_id: str) -> models.Record | None:
    """Recupera un producto mediante su UUID."""

    records = client.retrieve(
        collection_name=RESOURCE_NAME,
        ids=[record_id],
        with_payload=True,
        with_vectors=True
    )

    return records[0] if records else None


def get_product_by_product_id(
    product_id: str
) -> models.Record | None:
    """Recupera un producto mediante su identificador comercial."""

    # Buscar por el campo product_id del payload
    records, _ = client.scroll(
        collection_name=RESOURCE_NAME,
        scroll_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="product_id",
                    match=models.MatchValue(value=product_id)
                )
            ]
        ),
        limit=1,
        with_payload=True,
        with_vectors=False
    )

    return records[0] if records else None


def detect_duplicate(
    embedding: list[float],
    threshold: float,
    exclude_id: str | None = None
) -> dict:
    """Detecta posibles duplicados mediante similitud vectorial."""

    # Validar el umbral de similitud coseno
    if not -1.0 <= threshold <= 1.0:
        raise ValueError("Invalid similarity threshold")

    result_filter = None

    # Excluir el propio producto durante una actualización
    if exclude_id is not None:

        result_filter = models.Filter(
            must_not=[
                models.HasIdCondition(
                    has_id=[exclude_id]
                )
            ]
        )

    # Recuperar el candidato más parecido
    response = client.query_points(
        collection_name=RESOURCE_NAME,
        query=embedding,
        query_filter=result_filter,
        search_params=models.SearchParams(
            hnsw_ef=HNSW_EF,
            exact=False
        ),
        limit=1,
        with_payload=True,
        with_vectors=False
    ).points

    # Controlar el caso en el que no existan candidatos
    if not response:
        return {
            "is_duplicate": False,
            "candidate_id": None,
            "score": None
        }

    candidate = response[0]

    # Comparar la similitud con el umbral establecido
    return {
        "is_duplicate": candidate.score >= threshold,
        "candidate_id": candidate.payload["product_id"],
        "score": float(candidate.score)
    }


def create_product(
    payload: dict,
    e5_model,
    threshold: float | None = None,
    check_duplicates: bool = True
) -> dict:
    """Inserta un producto después de comprobar su unicidad."""

    # Normalizar los valores del payload
    payload = clean_payload(payload)

    # Comprobar que existen todos los campos del catálogo
    missing_fields = PRODUCT_COLUMNS - set(payload)

    if missing_fields:
        raise ValueError(
            f"Missing product fields: {sorted(missing_fields)}"
        )

    record_id = payload["record_id"]
    product_id = payload["product_id"]

    if not record_id or not product_id:
        raise ValueError("Product identifiers cannot be empty")

    # Comprobar si existe el mismo UUID
    if get_product(record_id) is not None:
        return {
            "success": False,
            "record_id": record_id,
            "reason": "Record ID already exists"
        }

    # Comprobar si existe el mismo identificador comercial
    if get_product_by_product_id(product_id) is not None:
        return {
            "success": False,
            "record_id": record_id,
            "reason": "Product ID already exists"
        }

    # Generar el embedding del producto
    embedding = generate_product_embedding(
        payload,
        e5_model
    )

    # Comprobar si existe un duplicado semántico
    if check_duplicates:

        if threshold is None:
            raise ValueError("Duplicate threshold is required")

        duplicate = detect_duplicate(
            embedding,
            threshold
        )

        if duplicate["is_duplicate"]:
            return {
                "success": False,
                "record_id": record_id,
                "reason": "Potential duplicate",
                **duplicate
            }

    # Insertar el producto en Qdrant
    result = client.upsert(
        collection_name=RESOURCE_NAME,
        points=[
            models.PointStruct(
                id=record_id,
                vector=embedding,
                payload=payload
            )
        ],
        wait=True
    )

    return {
        "success": result.status == models.UpdateStatus.COMPLETED,
        "record_id": record_id,
        "operation": "CREATE",
        "skipped": False,
        "embedding_updated": True
    }


def update_product(
    record_id: str,
    changes: dict,
    e5_model,
    threshold: float | None = None,
    check_duplicates: bool = True
) -> dict:
    """Actualiza un producto y su embedding cuando sea necesario."""

    # Recuperar el producto existente
    product = get_product(record_id)

    if product is None:
        return {
            "success": False,
            "record_id": record_id,
            "reason": "Product not found"
        }

    # Impedir modificaciones de los identificadores
    if "record_id" in changes or "product_id" in changes:
        raise ValueError("Product identifiers cannot be modified")

    # Normalizar los nuevos valores
    changes = clean_payload(changes)

    # Conservar únicamente los campos que realmente cambian
    effective_changes = {
        key: value
        for key, value in changes.items()
        if product.payload.get(key) != value
    }

    # Evitar escrituras innecesarias
    if not effective_changes:
        return {
            "success": True,
            "record_id": record_id,
            "operation": "UPDATE",
            "skipped": True,
            "embedding_updated": False,
            "reason": "Product already updated"
        }

    # Construir el payload actualizado
    updated_payload = {
        **product.payload,
        **effective_changes
    }

    # Construir la representación textual anterior
    old_text = compose_product_text(
        pd.Series(product.payload)
    )

    # Construir la representación textual actualizada
    new_text = compose_product_text(
        pd.Series(updated_payload)
    )

    # Comprobar si cambia la representación vectorial
    text_changed = old_text != new_text

    if text_changed:

        # Generar un nuevo embedding
        embedding = generate_product_embedding(
            updated_payload,
            e5_model
        )

        # Comprobar duplicados excluyendo el propio producto
        if check_duplicates:

            if threshold is None:
                raise ValueError("Duplicate threshold is required")

            duplicate = detect_duplicate(
                embedding,
                threshold,
                exclude_id=record_id
            )

            if duplicate["is_duplicate"]:
                return {
                    "success": False,
                    "record_id": record_id,
                    "reason": "Potential duplicate",
                    **duplicate
                }

        # Actualizar tanto el vector como el payload
        result = client.upsert(
            collection_name=RESOURCE_NAME,
            points=[
                models.PointStruct(
                    id=record_id,
                    vector=embedding,
                    payload=updated_payload
                )
            ],
            wait=True
        )

    else:

        # Actualizar únicamente los metadatos modificados
        result = client.set_payload(
            collection_name=RESOURCE_NAME,
            payload=effective_changes,
            points=[record_id],
            wait=True
        )

    return {
        "success": result.status == models.UpdateStatus.COMPLETED,
        "record_id": record_id,
        "operation": "UPDATE",
        "skipped": False,
        "embedding_updated": text_changed
    }


def delete_product(record_id: str) -> dict:
    """Elimina un producto de Qdrant de forma idempotente."""

    # Comprobar si el producto ya ha sido eliminado
    if get_product(record_id) is None:
        return {
            "success": True,
            "record_id": record_id,
            "operation": "DELETE",
            "skipped": True,
            "reason": "Product already deleted"
        }

    # Eliminar el punto de la colección
    result = client.delete(
        collection_name=RESOURCE_NAME,
        points_selector=models.PointIdsList(
            points=[record_id]
        ),
        wait=True
    )

    return {
        "success": result.status == models.UpdateStatus.COMPLETED,
        "record_id": record_id,
        "operation": "DELETE",
        "skipped": False
    }


def apply_catalog_events(
    events: pd.DataFrame,
    e5_model
) -> list[dict]:
    """Aplica ordenadamente los eventos oficiales del catálogo."""

    # Validar la estructura del DataFrame
    required_columns = PRODUCT_COLUMNS | {
        "sequence",
        "event_id",
        "operation"
    }

    missing_columns = required_columns - set(events.columns)

    if missing_columns:
        raise ValueError(
            f"Missing event columns: {sorted(missing_columns)}"
        )

    # Comprobar que los identificadores de eventos son únicos
    if events["event_id"].duplicated().any():
        raise ValueError("Duplicate event IDs")

    if events["sequence"].duplicated().any():
        raise ValueError("Duplicate event sequences")

    # Ordenar los eventos según su secuencia
    ordered_events = events.sort_values("sequence")

    results = []

    for _, event in ordered_events.iterrows():

        record_id = event["record_id"]
        operation = event["operation"].strip().upper()

        # Procesar altas y actualizaciones
        if operation == "UPSERT":

            # Extraer los campos del producto
            payload = clean_payload({
                key: event[key]
                for key in PRODUCT_COLUMNS
            })

            # Recuperar el producto existente
            product = get_product(record_id)

            if product is None:

                # Insertar el producto sin bloquear eventos oficiales
                result = create_product(
                    payload=payload,
                    e5_model=e5_model,
                    check_duplicates=False
                )

            else:

                # Comprobar que el identificador comercial coincide
                if product.payload["product_id"] != payload["product_id"]:
                    raise ValueError(
                        f"Product ID mismatch: {record_id}"
                    )

                # Excluir los identificadores de la actualización
                changes = {
                    key: value
                    for key, value in payload.items()
                    if key not in {"record_id", "product_id"}
                }

                # Actualizar el producto
                result = update_product(
                    record_id=record_id,
                    changes=changes,
                    e5_model=e5_model,
                    check_duplicates=False
                )

        # Procesar eliminaciones
        elif operation == "DELETE":

            result = delete_product(record_id)

        else:
            raise ValueError(
                f"Unknown operation: {operation}"
            )

        # Registrar el resultado del evento
        results.append({
            **result,
            "sequence": int(event["sequence"]),
            "event_id": event["event_id"],
            "event_operation": operation,
            "product_id": event["product_id"]
        })

        # Detener el procesamiento si una operación falla
        if not result["success"]:
            raise RuntimeError(
                f"Event {event['event_id']} failed: {result}"
            )

    return results