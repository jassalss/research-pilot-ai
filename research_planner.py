import os

from pydantic import BaseModel, Field
from llm import client


# Define the expected output structure
class ResearchPlan(BaseModel):
    research_objective: str
    search_queries: list[str] = Field(
        min_length=3,
        max_length=3
    )


# Generate a research plan
def create_research_plan(query: str) -> ResearchPlan:

    prompt = f"""
    You are an expert academic research planner.

    Research question:
    {query}

    Your responsibilities:

    1. Identify the main research objective.
    2. Generate exactly three distinct search queries.
    3. Optimize the queries for academic paper retrieval.
    4. Keep each query concise and relevant.
    5. Preserve the main technical concepts.
    6. Avoid unrelated research topics.
    """

    response = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL"),
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_json_schema": ResearchPlan.model_json_schema()
        }
    )

    if not response.text:
        raise ValueError("Gemini returned an empty research plan.")

    return ResearchPlan.model_validate_json(response.text)


# Independent testing
if __name__ == "__main__":

    plan = create_research_plan(
        "Aircraft engine failure prediction using LSTM"
    )

    print(plan.model_dump_json(indent=4))