from fastapi import FastAPI
from pydantic import BaseModel
from llm import generate_response
from paper_search import search_papers
from fastapi import Query
from research_agent import generate_research_summary
from pydantic import Field

app = FastAPI(
    title="ResearchPilot AI",
    description="Agentic AI Research Assistant",
    version="1.0.0"
)

class PromptRequest(BaseModel):
    prompt: str


@app.get("/health")
def health_check():
    return {"status": "running"}


@app.post("/generate")
def generate(request: PromptRequest):
    result = generate_response(request.prompt)

    return {"response": result}

@app.get("/papers")
def get_papers(
    query: str = Query(min_length=3),
    max_results: int = Query(default=5, ge=1, le=10)
):
    papers = search_papers(query, max_results)

    return {
        "query": query,
        "total_results": len(papers),
        "papers": papers
    }
class ResearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=500)
    max_results: int = Field(default=3, ge=1, le=10)

@app.post("/research")
def research(request: ResearchRequest):

    summary = generate_research_summary(
        request.query,
        request.max_results
    )

    return {
        "query": request.query,
        "summary": summary
    }