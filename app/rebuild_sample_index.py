from pathlib import Path
import json
import numpy as np

from sentence_transformers import SentenceTransformer
import chromadb

ROOT = Path(__file__).resolve().parent.parent
CHUNKS_FILE = ROOT / 'vector_db' / 'chunks.json'
PERSIST_DIR = ROOT / 'vector_db'
COLLECTION = 'legal_assistant'
SAMPLE_SIZE = 500


def main():
    data = json.loads(CHUNKS_FILE.read_text(encoding='utf-8'))
    sample = data[:SAMPLE_SIZE]
    texts = [item['text'] for item in sample]
    ids = [item['chunk_id'] for item in sample]
    metadatas = [item['metadata'] for item in sample]

    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)

    client = chromadb.PersistentClient(path=str(PERSIST_DIR))
    coll = client.get_or_create_collection(name=COLLECTION)
    # delete existing small sample ids to avoid duplicates
    try:
        existing = coll.get(include=['ids'])
        if existing and existing.get('ids'):
            existing_ids = existing['ids']
            # keep as is
    except Exception:
        existing_ids = []

    coll.add(ids=ids, embeddings=embeddings.tolist(), documents=texts, metadatas=metadatas)
    print('Added', len(ids), 'documents to collection')
    print('Collection count', coll.count())


if __name__ == '__main__':
    main()
