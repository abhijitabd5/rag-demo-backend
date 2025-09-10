# from src.config.settings import settings
# from src.embeddings.embeddings import embed_texts, get_embedding_model
# import src.retriever.pinecone_client as pc
#
# def main():
#     # init
#     pc.init_pinecone()
#     dim = 384  # embedding dim for all-MiniLM-L6-v2
#     pc.create_index_if_not_exists(settings.PINECONE_INDEX, dimension=dim)
#
#     index = pc.get_index(settings.PINECONE_INDEX)
#
#     # sample data
#     texts = ["Hello world from doc A", "Another doc B about cats"]
#     ids = ["docA", "docB"]
#     embs = embed_texts(texts, model=get_embedding_model(settings.EMBEDDING_MODEL))
#     vectors = [(ids[i], embs[i].tolist(), {"text": texts[i]}) for i in range(len(texts))]
#     index.upsert(vectors)
#
#     # query
#     q = "Tell me about cats"
#     q_emb = embed_texts(q, model=get_embedding_model(settings.EMBEDDING_MODEL))[0].tolist()
#     res = index.query(q_emb, top_k=1, include_metadata=True)
#     print(res)
#
# if __name__ == "__main__":
#     main()