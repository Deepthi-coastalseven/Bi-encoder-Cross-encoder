from sentence_transformers import CrossEncoder

# Load CrossEncoder model
model = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

# Sample documents
documents = [
    "The actual cost of visual effects was INR 465,000.",
    "The planned budget for visual effects was INR 420,000.",
    "The camera department spent INR 285,000.",
    "Visual effects exceeded the budget by INR 45,000.",
    "Color grading starts after picture lock."
]

# User query
query = input("Enter your question: ")

# Create query-document pairs
pairs = [(query, document) for document in documents]

# Predict relevance scores
scores = model.predict(pairs)

# Rank documents
ranked_results = sorted(
    zip(documents, scores),
    key=lambda item: item[1],
    reverse=True
)

print("\n--- CROSSENCODER RESULTS ---")

for rank, (document, score) in enumerate(ranked_results, 1):
    print(f"{rank}. {document} | Score: {float(score):.4f}")