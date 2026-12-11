from qdrant_client import QdrantClient
from config import QDRANT_URL

# Inicializar el cliente de Qdrant
client = QdrantClient(url=QDRANT_URL)