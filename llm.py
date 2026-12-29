import os
from google import genai
from dotenv import load_dotenv

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

def generate_response(prompt: str) -> str:

    response = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL"),
        contents=prompt
    )

    return response.text
if __name__ == "__main__":
    result = generate_response(
        "Explain agentic AI in three sentences."
    )

    print(result)