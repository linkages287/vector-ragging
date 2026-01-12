"""
Query script for searching through embeddings using questions.

This script loads pre-computed embeddings from embeddings.npy and allows
you to query them with natural language questions.
"""

from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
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
    
    # Compute pairwise similarities (query + chunks)
    all_similarities = cosine_similarity(all_embeddings)
    
    # Print header
    header = "        Query "
    for i in range(len(results)):
        header += f"Ch{results[i]['chunk_index']:3d}  "
    print(header)
    print("-" * len(header))
    
    # Print query row (query to query and query to chunks)
    query_row = "Query   "
    for j in range(len(all_similarities[0])):
        sim = all_similarities[0, j]
        query_row += f"{sim:.3f} "
    print(query_row)
    
    # Print chunk rows (chunks to query and chunks to chunks)
    for i, result_i in enumerate(results):
        row = f"Ch{result_i['chunk_index']:3d}  "
        for j in range(len(all_similarities[i+1])):
            sim = all_similarities[i+1, j]
            row += f"{sim:.3f} "
        print(row)
    print()
    
    # Print query self-similarity explicitly
    query_self_sim = all_similarities[0, 0]
    print(f"Query Self-Similarity (Query to Query): {query_self_sim:.4f}")
    print()
    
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
