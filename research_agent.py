import time

from llm import generate_response
from paper_search import search_papers
from reflection import reflect_on_report, revise_report
from citation_verifier import verify_citations


def generate_research_summary(query: str, max_results: int = 3):

    # Start execution timer
    start_time = time.perf_counter()

    # Step 1: Retrieve research papers
    papers = search_papers(query, max_results)

    if not papers:
        return {
            "message": "No research papers found.",
            "sources": [],
            "execution_time": round(
                time.perf_counter() - start_time, 2
            )
        }

    # Step 2: Build research context
    context = ""

    for index, paper in enumerate(papers, start=1):
        context += f"""
        Paper [{index}]
        Title: {paper['title']}
        Authors: {', '.join(paper['authors'])}
        Abstract: {paper['abstract']}
        Published: {paper['published']}
        URL: {paper['url']}
        """

    # Step 3: Create research prompt
    prompt = f"""
    You are an academic research assistant.

    Research topic: {query}

    Using only the research papers provided below:

    1. Provide an overview of the research topic.
    2. Explain the key findings of each paper.
    3. Compare their approaches.
    4. Identify research gaps supported by the abstracts.
    5. Cite each paper using [1], [2], etc.
    6. Do not invent information.
    7. If information is insufficient, acknowledge it.

    Research papers:
    {context}
    """

    # Step 4: Generate initial report
    original_report = generate_response(prompt)

    # Step 5: Reflect on the original report
    reflection = reflect_on_report(
        original_report,
        context
    )

    # Step 6: Generate revised report
    revised_report = revise_report(
        original_report,
        reflection,
        context
    )

    # Step 7: Verify citations
    citation_check = verify_citations(
        revised_report,
        papers
    )

    # Step 8: Calculate execution time
    execution_time = time.perf_counter() - start_time

    # Step 9: Return final results
    return {
        "original_report": original_report,
        "reflection": reflection,
        "revised_report": revised_report,
        "sources": papers,
        "citation_check": citation_check,
        "execution_time": round(execution_time, 2)
    }


