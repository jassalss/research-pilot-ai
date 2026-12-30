import time

from llm import generate_response
from paper_search import search_multiple_queries
from research_planner import create_research_plan
from relevance_ranker import rank_papers
from reflection import reflect_on_report, revise_report
from citation_verifier import verify_citations


def generate_research_summary(query: str, max_results: int = 5):

    start_time = time.perf_counter()

    # Step 1: Generate research plan
    plan = create_research_plan(query)

    # Step 2: Retrieve research papers
    papers = search_multiple_queries(
        plan.search_queries,
        max_results=5
    )

    if not papers:
        return {
            "message": "No research papers found.",
            "sources": [],
            "execution_time": round(
                time.perf_counter() - start_time, 2
            )
        }

    # Step 3: Rank papers by semantic similarity
    ranked_papers = rank_papers(
        query,
        papers,
        top_k=max_results
    )

    # Step 4: Build research context
    context = ""

    for index, paper in enumerate(ranked_papers, start=1):
        context += f"""
        Paper [{index}]
        Title: {paper['title']}
        Authors: {', '.join(paper['authors'])}
        Abstract: {paper['abstract']}
        Published: {paper['published']}
        URL: {paper['url']}
        """

    # Step 5: Generate initial report
    prompt = f"""
    You are an academic research assistant.

    Research topic: {query}

    Research objective: {plan.research_objective}

    Using only the provided research abstracts:

    1. Provide an overview of the research topic.
    2. Explain the key findings.
    3. Compare research methodologies.
    4. Identify research gaps.
    5. Cite sources using [1], [2], etc.
    6. Do not invent information.
    7. Acknowledge insufficient evidence.
    8. Exclude irrelevant findings.

    Research papers:
    {context}
    """

    original_report = generate_response(prompt)

    # Step 6: Reflection
    reflection = reflect_on_report(
        original_report,
        context
    )

    # Step 7: Revision
    revised_report = revise_report(
        original_report,
        reflection,
        context
    )

    # Step 8: Citation verification
    citation_check = verify_citations(
        revised_report,
        ranked_papers
    )

    # Step 9: Execution time
    execution_time = time.perf_counter() - start_time

    return {
        "research_objective": plan.research_objective,
        "search_queries": plan.search_queries,
        "papers_retrieved": len(papers),
        "papers_selected": len(ranked_papers),
        "original_report": original_report,
        "reflection": reflection,
        "revised_report": revised_report,
        "sources": ranked_papers,
        "citation_check": citation_check,
        "execution_time": round(execution_time, 2)
    }


if __name__ == "__main__":

    result = generate_research_summary(
        "Aircraft engine failure prediction using LSTM",
        5
    )

    print(result)