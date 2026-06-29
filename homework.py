import numpy as np
from gitsource import GithubRepositoryDataReader, chunk_documents
from minsearch import Index, VectorSearch

from embedder import Embedder

# -------------------------------------------------------------------------
# Inicialización del Embedder ONNX
# -------------------------------------------------------------------------
# Cargamos el modelo local Xenova/all-MiniLM-L6-v2 descargado previamente
embedder = Embedder()


def print_question_header(q_num, description):
    print(f"\n{'=' * 50}\n{q_num}: {description}\n{'=' * 50}")


# -------------------------------------------------------------------------
# Q1. Embedding a query
# -------------------------------------------------------------------------
print_question_header("Q1", "Embedding a query")

query_q1 = "How does approximate nearest neighbor search work?"
v_q1 = embedder.encode(query_q1)

print(f"Query: '{query_q1}'")
print(f"Dimensiones del vector: {len(v_q1)}")
print(f"Primer valor (v[0]): {v_q1[0]:.2f}")


# -------------------------------------------------------------------------
# Carga de Datos y Dataset de Conocimiento
# -------------------------------------------------------------------------
print("\n[INFO] Cargando documentos desde el repositorio de GitHub...")
reader = GithubRepositoryDataReader(
    repo_owner="DataTalksClub",
    repo_name="llm-zoomcamp",
    commit_id="8c1834d",
    allowed_extensions={"md"},
    filename_filter=lambda path: "/lessons/" in path,
)

documents = [file.parse() for file in reader.read()]
print(f"[INFO] Se han cargado {len(documents)} páginas de lecciones.")


# -------------------------------------------------------------------------
# Q2. Cosine similarity
# -------------------------------------------------------------------------
print_question_header("Q2", "Cosine similarity")

target_filename = "02-vector-search/lessons/07-sqlitesearch-vector.md"
# Buscamos el documento específico por su filename
target_doc = next(doc for doc in documents if doc["filename"] == target_filename)

# Generamos el embedding de su contenido
v_doc = embedder.encode(target_doc["content"])

# Al estar normalizados los vectores por el Embedder, el producto punto es la similitud coseno
cosine_sim = np.dot(v_q1, v_doc)
print(f"Documento: {target_filename}")
print(f"Similitud Coseno con Q1: {cosine_sim:.2f}")


# -------------------------------------------------------------------------
# Q3. Chunking and search by hand
# -------------------------------------------------------------------------
print_question_header("Q3", "Chunking and search by hand")

# Chunking de los documentos con los parámetros del homework
chunks = chunk_documents(documents, size=2000, step=1000)
print(f"[INFO] Documentos divididos en {len(chunks)} chunks.")

# Extraemos el texto de todos los chunks y generamos la matriz de embeddings
chunk_contents = [chunk["content"] for chunk in chunks]
X = embedder.encode_batch(chunk_contents)  # Devuelve una matriz numpy

# Calculamos los scores por producto punto (búsqueda exacta/fuerza bruta)
scores = X.dot(v_q1)

# Identificamos el índice del score más alto
best_chunk_idx = np.argmax(scores)
best_chunk = chunks[best_chunk_idx]

print(f"Score más alto: {scores[best_chunk_idx]:.4f}")
print(f"Pertenece al archivo: '{best_chunk['filename']}'")


# -------------------------------------------------------------------------
# Q4. Vector search with minsearch
# -------------------------------------------------------------------------
print_question_header("Q4", "Vector search with minsearch")

# Inicializamos el índice vectorial de minsearch (acepta keyword_fields para filtros opcionales)
vs_index = VectorSearch(keyword_fields=["filename"])

# El método .fit() de VectorSearch requiere:
# 1. La matriz numpy de embeddings (X)
# 2. La lista de diccionarios/chunks correspondiente
vs_index.fit(X, chunks)

query_q4 = "What metric do we use to evaluate a search engine?"
# Para buscar en VectorSearch, pasamos el embedding codificado de la query
v_q4 = embedder.encode(query_q4)
vector_results_q4 = vs_index.search(v_q4, num_results=5)

if vector_results_q4:
    print(f"Query: '{query_q4}'")
    print(f"Primer resultado (filename): '{vector_results_q4[0]['filename']}'")


# -------------------------------------------------------------------------
# Q5. Text search vs vector search
# -------------------------------------------------------------------------
print_question_header("Q5", "Text search vs vector search")

# Inicializamos el índice de texto (keyword tradicional BM25/TF-IDF)
text_index = Index(text_fields=["content"])
text_index.fit(chunks)

query_q5 = "How do I store vectors in PostgreSQL?"
v_q5 = embedder.encode(query_q5)

# Obtenemos el Top 5 de ambos enfoques
vector_results_q5 = vs_index.search(v_q5, num_results=5)
text_results_q5 = text_index.search(query_q5, num_results=5) # El texto usa el string original

# Extraemos los filenames únicos de cada resultado
vector_files = {doc["filename"] for doc in vector_results_q5}
text_files = {doc["filename"] for doc in text_results_q5}

# Encontramos la diferencia (aparece en vector pero NO en texto)
diff_files = vector_files - text_files

print(f"Query: '{query_q5}'")
print(f"Archivos en vector results: {vector_files}")
print(f"Archivos en text results: {text_files}")
print(f"\nAparece en vector pero NO en texto: {diff_files}")


# -------------------------------------------------------------------------
# Q6. Hybrid search
# -------------------------------------------------------------------------
print_question_header("Q6", "Hybrid search")

def rrf(result_lists, k=60, num_results=5):
    scores = {}
    docs = {}

    for results in result_lists:
        for rank, doc in enumerate(results):
            # Usamos la combinación de filename y la posición de inicio del chunk como clave única
            key = (doc["filename"], doc.get("start", 0))
            scores[key] = scores.get(key, 0) + 1 / (k + rank)
            docs[key] = doc

    ranked = sorted(scores, key=scores.get, reverse=True)
    return [docs[key] for key in ranked[:num_results]]

query_q6 = "How do I give the model access to tools?"
v_q6 = embedder.encode(query_q6)

# Buscamos en ambos motores para la nueva query (pasando el vector a vs_index y el texto a text_index)
vector_res_q6 = vs_index.search(v_q6, num_results=10)
text_res_q6 = text_index.search(query_q6, num_results=10)

# Combinamos usando Reciprocal Rank Fusion (RRF)
hybrid_results = rrf([vector_res_q6, text_res_q6], num_results=5)

print(f"Query: '{query_q6}'")
if hybrid_results:
    print(f"Primer resultado tras RRF: '{hybrid_results[0]['filename']}'")
