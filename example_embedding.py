"""
Example script for using mxbai-embed-large-v1 embedding model locally.

The model will be automatically downloaded from Hugging Face on first use
and cached locally for future use.
"""

from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import json

# Load the model (will download automatically on first run)
# The model will be cached in ~/.cache/huggingface/hub/
print("Loading mxbai-embed-large-v1 model...")
model = SentenceTransformer("mixedbread-ai/mxbai-embed-large-v1")
print("Model loaded successfully!")

# Load data from JSON file
print("\n--- Loading data from JSON file ---")
json_file = "condiciones-generales_chunks.json"
with open(json_file, 'r', encoding='utf-8') as f:
    chunks_data = json.load(f)

# Extract text from each chunk
sentences = [chunk['text'] for chunk in chunks_data]
print(f"Loaded {len(sentences)} chunks from {json_file}")

# Example 1: Basic embedding generation
print("\n--- Example 1: Basic Embeddings ---")

embeddings = model.encode(sentences)
print(f"Generated embeddings shape: {embeddings.shape}")
print(f"Number of sentences: {len(sentences)}")
print(f"Embedding dimension: {embeddings.shape[1]}")
# Save the embeddings array
embeddings_file = "embeddings.npy"
np.save(embeddings_file, embeddings)
print(f"\nSaved embeddings to: {embeddings_file}")
print(f"To load later: embeddings = np.load('{embeddings_file}')")

# Example 2: Semantic similarity
print("\n--- Example 2: Semantic Similarity ---")
from sklearn.metrics.pairwise import cosine_similarity

# Compute similarity between first sentence and others (show top 5)
similarities = cosine_similarity([embeddings[0]], embeddings[1:])[0]
print(f"Similarity between first chunk and others (showing top 5):")
# Get top 5 most similar
top_indices = np.argsort(similarities)[-5:][::-1]
for i, idx in enumerate(top_indices, 1):
    sent_preview = sentences[idx + 1][:100] + "..." if len(sentences[idx + 1]) > 100 else sentences[idx + 1]
    print(f"  {i}. [{idx + 1}] '{sent_preview}': {similarities[idx]:.4f}")

# Example 3: Retrieval task (with query prompt)
print("\n--- Example 3: Retrieval Task (with Query Prompt) ---")
# For retrieval tasks, use the prompt: "Represent this sentence for searching relevant passages:"
query = "What is someone eating?"
query_with_prompt = f"Represent this sentence for searching relevant passages: {query}"

# Encode query with prompt
query_embedding = model.encode([query_with_prompt])

# Encode documents without prompt
document_embeddings = model.encode(sentences)

# Find most similar document
similarities = cosine_similarity(query_embedding, document_embeddings)[0]
most_similar_idx = np.argmax(similarities)

print(f"Query: '{query}'")
most_similar_text = sentences[most_similar_idx]
preview = most_similar_text[:200] + "..." if len(most_similar_text) > 200 else most_similar_text
print(f"Most relevant passage (chunk {most_similar_idx}): '{preview}'")
print(f"Similarity score: {similarities[most_similar_idx]:.4f}")

print("\n--- Top 5 similarity scores ---")
top_indices = np.argsort(similarities)[-5:][::-1]
for rank, idx in enumerate(top_indices, 1):
    sent_preview = sentences[idx][:100] + "..." if len(sentences[idx]) > 100 else sentences[idx]
    print(f"  {rank}. [Chunk {idx}] '{sent_preview}': {similarities[idx]:.4f}")

# 3D Visualization
print("\n--- Creating 3D Visualization ---")
# Reduce dimensions from 1024 to 3D using PCA
pca = PCA(n_components=3)
embeddings_3d = pca.fit_transform(embeddings)

print(f"Reduced embeddings shape: {embeddings_3d.shape}")
print(f"Explained variance ratio: {pca.explained_variance_ratio_}")
print(f"Total variance explained: {sum(pca.explained_variance_ratio_):.4f}")

# Create 3D plot
fig = plt.figure(figsize=(14, 10))
ax = fig.add_subplot(111, projection='3d')

# Use a colormap for many points
num_points = len(embeddings_3d)
colors = plt.cm.viridis(np.linspace(0, 1, num_points))

# Plot all points
for i, (x, y, z) in enumerate(embeddings_3d):
    ax.scatter(x, y, z, c=[colors[i]], s=50, alpha=0.6)
    # Only label first 20 points to avoid clutter
    if i < 20:
        ax.text(x, y, z, f'  {i}', fontsize=7)

ax.set_xlabel('PC1')
ax.set_ylabel('PC2')
ax.set_zlabel('PC3')
ax.set_title(f'3D Visualization of {num_points} Chunk Embeddings\n(Reduced from 1024D using PCA)')

# Save the plot
plot_file = "embeddings_3d.png"
plt.savefig(plot_file, dpi=150, bbox_inches='tight')
print(f"Saved 3D visualization to: {plot_file}")

# Show the plot
plt.show()
