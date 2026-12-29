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