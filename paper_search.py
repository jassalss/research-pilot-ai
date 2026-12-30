import arxiv

def search_papers(query: str, max_results: int = 5):

    client = arxiv.Client()

    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance
    )

    results = client.results(search)

    papers = []

    for result in results:
        papers.append({
            "title": result.title,
            "authors": [author.name for author in result.authors],
            "abstract": result.summary,
            "published": result.published.date().isoformat(),
            "url": result.entry_id
        })

    return papers

def search_multiple_queries(
    queries: list[str],
    max_results: int = 5
) -> list[dict]:

    unique_papers = {}

    for query in queries:

        papers = search_papers(query, max_results)

        for paper in papers:

            paper_id = paper["url"]

            if paper_id not in unique_papers:
                unique_papers[paper_id] = paper

    return list(unique_papers.values())