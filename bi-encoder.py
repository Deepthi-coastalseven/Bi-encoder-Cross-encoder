from sentence_transformers import SentenceTransformer, util

# Load Bi-Encoder model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Sample documents
documents = [
    "The actual cost of visual effects was INR 465,000.",
    "The planned budget for visual effects was INR 420,000.",
    "The camera department spent INR 285,000.",
    "Visual effects exceeded the budget by INR 45,000.",
    "Color grading starts after picture lock."
]

# Document embeddings
document_embeddings = model.encode(
    documents, convert_to_tensor=True
)

# User query
query = input("Enter your question: ")

# Query embedding
query_embedding = model.encode(
    query, convert_to_tensor=True
)

# Calculate cosine similarity
scores = util.cos_sim(
    query_embedding, document_embeddings
)[0].tolist()

# Rank documents
ranked_results = sorted(
    zip(documents, scores),
    key=lambda item: item[1],
    reverse=True
)

print("\n--- BI-ENCODER RESULTS ---")

for rank, (document, score) in enumerate(ranked_results, 1):
    print(f"{rank}. {document} | Score: {score:.4f}")