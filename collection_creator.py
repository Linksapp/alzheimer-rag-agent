import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
import json

def create_collection():
    with open('alzheimer_articles.json', 'r', encoding='utf-8') as f:
        articles = json.load(f)
    embedding_model = SentenceTransformerEmbeddingFunction(
        model_name='NeuML/pubmedbert-base-embeddings',
        device='cuda',
        normalize_embeddings=True)
    client = chromadb.PersistentClient(path='./chroma')

    collection = client.create_collection(
        name='alzheimer_articles',
        embedding_function=embedding_model
        )

    for article in articles:
        abstract = article['abstract']

        chunks = [abstract[i:i+400] for i in range(0, len(abstract), 400)]

        for i, chunk in enumerate(chunks):
            collection.add(
                ids=[f'{article['id']}_{i}'],
                documents=[chunk],
                metadatas=[{
                    'title': article['title'],
                    'pmid': article['pmid'], 
                    'chunk_id': i
                }]
            )

if __name__ == '__main__':
    create_collection()
