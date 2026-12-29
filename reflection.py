from llm import generate_response


def reflect_on_report(report: str, context: str) -> str:

    prompt = f"""
    You are an academic research reviewer.

    Evaluate the research report against the source material.

    Identify:
    1. Unsupported claims.
    2. Missing important findings.
    3. Incorrect citations.
    4. Weaknesses in the analysis.
    5. Suggestions for improvement.

    Source material:
    {context}

    Research report:
    {report}

    Provide a structured critique.
    """

    return generate_response(prompt)


def revise_report(
    report: str,
    reflection: str,
    context: str
) -> str:

    prompt = f"""
    You are an academic research writer.

    Improve the original report using the critique.

    Original report:
    {report}

    Critique:
    {reflection}

    Source material:
    {context}

    Use only the provided sources.
    Remove unsupported claims.
    Correct citations.
    Return only the revised report.
    """

    return generate_response(prompt)