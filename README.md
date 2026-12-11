# Aurum Market — Bases de datos vectoriales

Sistema de búsqueda semántica y control de catálogo desarrollado en Python con FAISS, Qdrant y embeddings E5. El notebook contiene la implementación experimental, las justificaciones técnicas y el análisis de resultados.

## 1. Requisitos previos

- Python 3.12 (gestionado mediante `uv`).
- Docker y Docker Compose (Docker Desktop en macOS o Windows).
- `make`, Bash y `curl` para utilizar el Makefile (en Windows, se recomienda WSL).
- Conexión a Internet para descargar las dependencias, la imagen de Qdrant y el modelo `intfloat/multilingual-e5-small` durante la primera ejecución.

No se necesitan claves de API ni servicios cloud de pago.

## 2. Preparar el entorno

Desde una terminal situada en la raíz del repositorio, donde se encuentran `Makefile`, `pyproject.toml` y `docker-compose.yml`, ejecutar:

```bash
make setup
```

Este comando instala `uv` si no está disponible, prepara Python 3.12, sincroniza las dependencias, crea `.env` si no existe y registra el kernel de Jupyter `Python (Aurum Market)`.

Si `uv` no se reconoce después de instalarlo, abrir una nueva terminal y repetir el comando.

## 3. Configurar Qdrant

Comprobar que el archivo `.env`, situado en la raíz del repositorio, contiene las siguientes variables:

```dotenv
QDRANT_URL=http://localhost:6333
RESOURCE_NAME=aurum-market
```

`RESOURCE_NAME` es el nombre de la colección de trabajo. Debe ser exclusivo de este proyecto. La variable `QDRANT_COLLECTION` de la plantilla original no sustituye a `RESOURCE_NAME`.

Con Docker en ejecución, iniciar la base de datos:

```bash
docker compose up -d
docker compose ps
```

Comprobar que Qdrant está disponible en <http://localhost:6333/dashboard>.

## 4. Configurar los datos

Los archivos CSV y el catálogo comprimido deben estar en `data/`, siguiendo la estructura del conjunto de datos entregado.

La ejecución presentada utiliza la muestra de 1.500 productos. En `src/config.py` debe mantenerse:

```python
PRODUCTS_PATH = ESCI_DATA_DIRECTORY / "catalogo_muestra.csv"
```

Antes de iniciar los experimentos, comprobar también que `config.py` define las variables de exportación utilizadas por el notebook. Si no están presentes, añadirlas:

```python
EVALUATION_QUERIES = pd.read_csv(
    ESCI_DATA_DIRECTORY / "consultas_evaluacion.csv"
)
RESULTS_DIRECTORY = SESSION_ROOT / "results"
RESULTS_DIRECTORY.mkdir(parents=True, exist_ok=True)
```

## 5. Ejecutar el notebook

Desde la raíz del repositorio:

```bash
make lab
```

1. Abrir `notebooks/aurum_market.ipynb` en JupyterLab.
2. Seleccionar el kernel **Python (Aurum Market)**.
3. Partir de una colección vacía o de un nombre de colección nuevo (véase el apartado siguiente).
4. Ejecutar **Restart Kernel and Run All Cells** para ejecutar todas las celdas en orden.
5. Esperar a que finalicen la generación de embeddings, la ingesta, la optimización HNSW y las evaluaciones.

La primera ejecución puede tardar más debido a la descarga del modelo. Los resultados y tiempos pueden variar ligeramente según el hardware y la construcción del índice.

## 6. Repetir los experimentos desde cero

Qdrant conserva los datos en un volumen Docker. Reiniciar Jupyter o detener Docker no elimina el catálogo. Volver a ejecutar la ingesta después del CRUD puede restaurar productos eliminados y conservar los productos nuevos, alterando el recuento.

La opción más segura es cambiar `RESOURCE_NAME` en `.env` por un nombre nuevo y exclusivo del experimento, reiniciar el kernel y volver a ejecutar el notebook completo. El notebook creará la colección si no existe.

Si se desea reutilizar el mismo nombre, eliminar manualmente **solo la colección de este proyecto** desde el dashboard de Qdrant antes de ejecutar el notebook. Esta operación es destructiva y no debe realizarse sobre colecciones ajenas ni recursos compartidos.

## 7. Resultados generados

Al finalizar, el notebook exporta a `results/`:

| Archivo | Contenido |
|---|---|
| `resultados_busqueda.csv` | Top-10 de las 12 consultas ciegas (120 filas). |
| `resultados_duplicados.csv` | Predicciones de las 14 propuestas de alta ciegas. |
| `metricas_desarrollo.json` | Métricas de recuperación, latencias, configuración HNSW, duplicados, filtros, idempotencia y visibilidad. |

## 8. Detener el entorno

Cerrar JupyterLab y ejecutar:

```bash
docker compose down
```

Este comando detiene Qdrant sin eliminar su volumen persistente. No es necesario borrar el volumen ni el entorno virtual para repetir los experimentos.

## 9. Limitaciones

Los resultados de la entrega corresponden a la muestra de 1.500 productos. Se intentó ejecutar el catálogo completo de 15.000 productos, pero el kernel terminó inesperadamente durante la generación de embeddings, incluso tras reducir el tamaño de batch, procesar por bloques y probar CPU. La ejecución a escala completa queda pendiente de validación.

El entorno utilizado para los resultados presentados fue macOS ARM64, Python 3.12, PyTorch con MPS y Qdrant local mediante Docker.
