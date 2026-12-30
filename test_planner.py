from research_planner import create_research_plan
from paper_search import search_multiple_queries


query = "Aircraft engine failure prediction using LSTM"

# Generate research plan
plan = create_research_plan(query)

print("Research Objective:")
print(plan.research_objective)

print("\nGenerated Queries:")

for search_query in plan.search_queries:
    print(search_query)

# Retrieve papers
papers = search_multiple_queries(
    plan.search_queries,
    max_results=3
)

print("\nUnique papers found:", len(papers))

for index, paper in enumerate(papers, start=1):
    print(f"{index}. {paper['title']}")