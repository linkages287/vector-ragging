"""
Query script for searching through embeddings using questions.

This script loads pre-computed embeddings from embeddings.npy and allows
you to query them with natural language questions.
"""

from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import json
import sys


def load_embeddings(embeddings_file="embeddings.npy"):
    """Load embeddings from .npy file."""
    print(f"Loading embeddings from {embeddings_file}...")
    embeddings = np.load(embeddings_file)
    print(f"Loaded embeddings shape: {embeddings.shape}")
    return embeddings


def load_chunks(json_file="condiciones-generales_chunks.json"):
    """Load chunk texts from JSON file."""
    print(f"Loading chunks from {json_file}...")
    with open(json_file, 'r', encoding='utf-8') as f:
        chunks_data = json.load(f)
    sentences = [chunk['text'] for chunk in chunks_data]
    print(f"Loaded {len(sentences)} chunks")
    return sentences, chunks_data


def query_embeddings(question, embeddings, sentences, model, top_k=5):
    """
    Query embeddings with a question and return top-k most similar chunks.
    
    Args:
        question: The question/query string
        embeddings: Pre-computed embeddings array
        sentences: List of chunk texts
        model: SentenceTransformer model
        top_k: Number of top results to return
    
    Returns:
        results: List of dicts with chunk info
        query_embedding: The encoded query embedding
        all_similarities: All similarity scores for the query
    """
    # Use the retrieval prompt for queries
    query_with_prompt = f"Represent this sentence for searching relevant passages: {question}"
    
    # Encode the question
    query_embedding = model.encode([query_with_prompt])
    
    # Compute cosine similarity
    similarities = cosine_similarity(query_embedding, embeddings)[0]
    
    # Get top-k indices
    top_indices = np.argsort(similarities)[-top_k:][::-1]
    
    # Return results
    results = []
    for idx in top_indices:
        results.append({
            'chunk_index': int(idx),
            'similarity': float(similarities[idx]),
            'text': sentences[idx]
        })
    
    return results, query_embedding, similarities


def create_2d_visualization(question, results, embeddings, query_embedding, all_similarities):
    """Create a 2D visualization of the query and all chunks."""
    print("Creating 2D visualization with all chunks...")
    
    # Get retrieved chunk indices
    retrieved_indices = [r['chunk_index'] for r in results]
    
    # Combine query and all chunks for PCA fitting
    all_embeddings_for_pca = np.vstack([query_embedding, embeddings])
    
    # Reduce to 2D using PCA (fit on all embeddings including query)
    pca = PCA(n_components=2)
    all_embeddings_2d = pca.fit_transform(all_embeddings_for_pca)
    
    # Separate query and all chunks
    query_2d = all_embeddings_2d[0]
    all_chunks_2d = all_embeddings_2d[1:]
    
    # Get similarity scores for all chunks (for color coding)
    all_sim_scores = all_similarities
    
    # Normalize similarities for color mapping (0-1 range)
    min_sim = all_sim_scores.min()
    max_sim = all_sim_scores.max()
    normalized_sims = (all_sim_scores - min_sim) / (max_sim - min_sim) if max_sim > min_sim else all_sim_scores
    
    # Create the plot
    fig, ax = plt.subplots(figsize=(14, 12))
    
    # Plot all chunks colored by similarity to query
    scatter = ax.scatter(all_chunks_2d[:, 0], all_chunks_2d[:, 1], 
                         c=all_sim_scores, s=50, alpha=0.6, 
                         cmap='viridis', edgecolors='none',
                         label='All chunks (colored by similarity)')
    
    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Similarity to Query', fontsize=11)
    
    # Highlight retrieved chunks with larger markers and labels
    retrieved_chunks_2d = all_chunks_2d[retrieved_indices]
    retrieved_sims = [all_sim_scores[idx] for idx in retrieved_indices]
    
    # Plot retrieved chunks with distinct colors and labels
    colors = plt.cm.Set3(np.linspace(0, 1, len(results)))
    for i, (chunk_2d, result, sim) in enumerate(zip(retrieved_chunks_2d, results, retrieved_sims)):
        ax.scatter(chunk_2d[0], chunk_2d[1], 
                  c=[colors[i]], s=300, alpha=0.9, 
                  edgecolors='black', linewidths=3,
                  marker='o', zorder=5)
        # Add annotation with chunk number and similarity
        ax.annotate(f"Ch{result['chunk_index']}\n({sim:.3f})", 
                   (chunk_2d[0], chunk_2d[1]),
                   xytext=(8, 8), textcoords='offset points',
                   fontsize=9, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor='black'))
    
    # Plot query (larger, distinctive marker)
    ax.scatter(query_2d[0], query_2d[1], 
              c='red', s=500, alpha=1.0, 
              marker='*', edgecolors='darkred', linewidths=3,
              label='Query', zorder=10)
    ax.annotate('QUERY', 
               (query_2d[0], query_2d[1]),
               xytext=(15, 15), textcoords='offset points',
               fontsize=14, fontweight='bold', color='red',
               bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.7, edgecolor='red', linewidth=2))
    
    # Draw lines from query to retrieved chunks
    for chunk_2d, result in zip(retrieved_chunks_2d, results):
        ax.plot([query_2d[0], chunk_2d[0]], 
               [query_2d[1], chunk_2d[1]], 
               'orange', linestyle='--', alpha=0.5, linewidth=2, zorder=1)
    
    # Labels and title
    variance_explained = sum(pca.explained_variance_ratio_) * 100
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)', fontsize=12)
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)', fontsize=12)
    ax.set_title(f'2D Visualization: Query and All Chunks\n'
                f'Query: "{question[:70]}{"..." if len(question) > 70 else ""}"\n'
                f'Total variance explained: {variance_explained:.1f}% | '
                f'Retrieved: {len(results)} chunks', 
                fontsize=13, pad=20)
    
    # Add legend for retrieved chunks
    legend_elements = [
        plt.Line2D([0], [0], marker='*', color='w', markerfacecolor='red', 
                   markersize=15, markeredgecolor='darkred', markeredgewidth=2, label='Query'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', 
                   markersize=10, markeredgecolor='black', markeredgewidth=2, label='Retrieved chunks'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', 
                   markersize=8, alpha=0.6, label='All chunks')
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Save the plot
    plot_file = "query_results_2d.png"
    plt.tight_layout()
    plt.savefig(plot_file, dpi=150, bbox_inches='tight')
    print(f"Saved 2D visualization to: {plot_file}")
    
    # Show the plot
    plt.show()
    
    # Print PCA info
    print(f"PCA Explained Variance: PC1={pca.explained_variance_ratio_[0]*100:.2f}%, "
          f"PC2={pca.explained_variance_ratio_[1]*100:.2f}%, "
          f"Total={variance_explained:.2f}%")
    print(f"Similarity range: {all_sim_scores.min():.4f} to {all_sim_scores.max():.4f}")
    print()


def print_results(question, results, embeddings, all_similarities, query_embedding):
    """Pretty print the query results with similarity scores and chunk comparisons."""
    print(f"\n{'='*80}")
    print(f"Query: {question}")
    print(f"{'='*80}\n")
    
    # Print query self-similarity
    query_self_similarity = cosine_similarity(query_embedding, query_embedding)[0][0]
    print("QUERY SELF-SIMILARITY:")
    print(f"{'-'*80}")
    print(f"Query to Query: {query_self_similarity:.4f} (100.00%) {'█' * 50}")
    print()
    
    # Print query-to-chunks comparison
    print("QUERY-TO-CHUNKS SIMILARITY COMPARISON:")
    print(f"{'-'*80}")
    
    # Get embeddings for the retrieved chunks
    retrieved_indices = [r['chunk_index'] for r in results]
    retrieved_embeddings = embeddings[retrieved_indices]
    
    # Compute similarity between query and each retrieved chunk
    query_to_chunks = cosine_similarity(query_embedding, retrieved_embeddings)[0]
    
    print(f"{'Chunk':<10} {'Similarity':<15} {'Percentage':<15} {'Visual'}")
    print("-" * 80)
    for i, result in enumerate(results):
        similarity = query_to_chunks[i]
        similarity_pct = similarity * 100
        bar_length = int(similarity * 50)
        bar = "█" * bar_length
        print(f"Chunk {result['chunk_index']:3d}  {similarity:.4f}        {similarity_pct:5.2f}%        {bar}")
    print()
    
    # Print similarity scores summary
    print("SIMILARITY SCORES SUMMARY:")
    print(f"{'-'*80}")
    for i, result in enumerate(results, 1):
        similarity_pct = result['similarity'] * 100
        bar_length = int(result['similarity'] * 50)  # Scale to 50 chars
        bar = "█" * bar_length
        print(f"Result {i} - Chunk {result['chunk_index']:3d}: {result['similarity']:.4f} ({similarity_pct:5.2f}%) {bar}")
    print()
    
    # Print comparison matrix including query and retrieved chunks
    print("QUERY-TO-QUERY AND CHUNK SIMILARITY COMPARISON MATRIX:")
    print(f"{'-'*80}")
    
    # Get embeddings for the retrieved chunks
    retrieved_indices = [r['chunk_index'] for r in results]
    retrieved_embeddings = embeddings[retrieved_indices]
    
    # Combine query and chunk embeddings for full comparison
    all_embeddings = np.vstack([query_embedding, retrieved_embeddings])
    
    # Compute pairwise similarities (query + chunks) - use different variable name
    similarity_matrix = cosine_similarity(all_embeddings)
    
    # Print header
    header = "        Query "
    for i in range(len(results)):
        header += f"Ch{results[i]['chunk_index']:3d}  "
    print(header)
    print("-" * len(header))
    
    # Print query row (query to query and query to chunks)
    query_row = "Query   "
    for j in range(len(similarity_matrix[0])):
        sim = similarity_matrix[0, j]
        query_row += f"{sim:.3f} "
    print(query_row)
    
    # Print chunk rows (chunks to query and chunks to chunks)
    for i, result_i in enumerate(results):
        row = f"Ch{result_i['chunk_index']:3d}  "
        for j in range(len(similarity_matrix[i+1])):
            sim = similarity_matrix[i+1, j]
            row += f"{sim:.3f} "
        print(row)
    print()
    
    # Print query self-similarity explicitly
    query_self_sim = similarity_matrix[0, 0]
    print(f"Query Self-Similarity (Query to Query): {query_self_sim:.4f}")
    print()
    
    # Create 2D visualization (use original all_similarities parameter)
    create_2d_visualization(question, results, embeddings, query_embedding, all_similarities)
    
    # Print detailed results with text
    print("DETAILED RESULTS:")
    print(f"{'='*80}\n")
    for i, result in enumerate(results, 1):
        print(f"Result {i} - Chunk {result['chunk_index']} (Similarity: {result['similarity']:.4f})")
        print(f"{'-'*80}")
        text = result['text']
        # Print text with word wrap
        words = text.split()
        line = ""
        for word in words:
            if len(line + word) < 80:
                line += word + " "
            else:
                print(line)
                line = word + " "
        if line:
            print(line)
        print()


def main():
    """Main function to run the query interface."""
    # Load model
    print("Loading mxbai-embed-large-v1 model...")
    model = SentenceTransformer("mixedbread-ai/mxbai-embed-large-v1")
    print("Model loaded successfully!\n")
    
    # Load embeddings and chunks
    embeddings = load_embeddings("embeddings.npy")
    sentences, chunks_data = load_chunks("condiciones-generales_chunks.json")
    
    # Check that embeddings and sentences match
    if len(embeddings) != len(sentences):
        print(f"ERROR: Mismatch between embeddings ({len(embeddings)}) and sentences ({len(sentences)})")
        sys.exit(1)
    
    print(f"\n{'='*80}")
    print("Query Interface Ready!")
    print(f"{'='*80}\n")
    
    # Interactive mode or command line argument
    if len(sys.argv) > 1:
        # Query from command line
        question = " ".join(sys.argv[1:])
        results, query_emb, all_sims = query_embeddings(question, embeddings, sentences, model, top_k=5)
        print_results(question, results, embeddings, all_sims, query_emb)
    else:
        # Interactive mode
        print("Enter your questions (type 'quit' or 'exit' to stop):\n")
        while True:
            try:
                question = input("Question: ").strip()
                if question.lower() in ['quit', 'exit', 'q']:
                    print("Goodbye!")
                    break
                
                if not question:
                    continue
                
                # Get number of results
                try:
                    top_k = int(input("Number of results (default 5): ") or "5")
                except ValueError:
                    top_k = 5
                
                # Query and display results
                results, query_emb, all_sims = query_embeddings(question, embeddings, sentences, model, top_k=top_k)
                print_results(question, results, embeddings, all_sims, query_emb)
                
            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break
            except Exception as e:
                print(f"Error: {e}\n")


if __name__ == "__main__":
    main()
