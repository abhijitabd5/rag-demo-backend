from src.retriever.pinecone_client import PineconeClient

pc = PineconeClient()

# Text queries (will be embedded automatically)
responses = pc.query(namespace="example-namespace", queries=["vitamin C", "apples"], top_k=3)
for i, resp in enumerate(responses):
    print(f"Results for query #{i}:", resp)

# Or, pre-computed vector(s)
# vector = [0.1, 0.2, ...]  # matching embedding dim
# responses = pc.query("example-namespace", [vector], top_k=1)
