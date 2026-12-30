from sentence_transformers import SentenceTransformer, util


# Load the pretrained embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


def rank_papers(
    query: str,
    papers: list[dict],
    top_k: int = 5
) -> list[dict]:

    if not papers:
        return []

    # Step 1: Convert research query into an embedding
    query_embedding = model.encode(
        query,
        convert_to_tensor=True
    )

    # Step 2: Combine paper titles and abstracts
    documents = [
        f"{paper['title']} {paper['abstract']}"
        for paper in papers
    ]

    # Step 3: Convert documents into embeddings
    document_embeddings = model.encode(
        documents,
        convert_to_tensor=True
    )

    # Step 4: Calculate cosine similarity
    similarities = util.cos_sim(
        query_embedding,
        document_embeddings
    )[0]

    # Step 5: Assign relevance scores
    ranked_papers = []

    for paper, score in zip(papers, similarities):

        ranked_papers.append({
            **paper,
            "relevance_score": round(score.item(), 4)
        })

    # Step 6: Sort by relevance
    ranked_papers.sort(
        key=lambda paper: paper["relevance_score"],
        reverse=True
    )

    return ranked_papers[:top_k]


# Independent testing
if __name__ == "__main__":

    from research_planner import create_research_plan
    from paper_search import search_multiple_queries

    query = "Aircraft engine failure prediction using LSTM"

    plan = create_research_plan(query)

    papers = search_multiple_queries(
        plan.search_queries,
        max_results=5
    )

    ranked_papers = rank_papers(
        query,
        papers,
        top_k=5
    )

    print("\nRanked Research Papers:\n")

    for index, paper in enumerate(ranked_papers, start=1):

        print(f"{index}. {paper['title']}")
        print(f"Similarity: {paper['relevance_score']}")
        print()