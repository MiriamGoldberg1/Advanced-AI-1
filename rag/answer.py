"""Answers a question from the retrieved chunks, as a Pydantic object with citations."""
import time
from types import SimpleNamespace

from pydantic import BaseModel, Field

from rag.chunking import Chunk

MODEL = "gemini-3.5-flash-lite"

SYSTEM = """אתה עונה על שאלות של לקוחות חברת הרכב "אופק רכב".
ענה רק על סמך הקטעים שבתוך <chunk>. אל תשתמש בידע כללי.
לכל טענה בתשובה, הוסף ציטוט: מזהה הקטע וציטוט מדויק מתוכו, מילה במילה.
אם הקטעים לא מספיקים כדי לענות, החזר insufficient_context=true, בלי ציטוטים.
ענה בעברית, במשפטים קצרים."""


class Citation(BaseModel):
    chunk_id: str = Field(description="The chunk id, exactly as it appears in <chunk id=...>")
    quote: str = Field(description="An exact quote from that chunk, word for word")


class Answer(BaseModel):
    answer: str
    citations: list[Citation]
    insufficient_context: bool


def build_context(chunks: list[Chunk]) -> str:
    return "\n\n".join(f'<chunk id="{c.id}">\n{c.text}\n</chunk>' for c in chunks)


def ask(question: str, chunks: list[Chunk], client=None) -> tuple[Answer, object]:
    """Returns the parsed Answer and the token usage. Needs GEMINI_API_KEY in the environment."""
    import httpx2
    from google import genai
    from google.genai import errors

    if client is None:
        client = genai.Client(http_options={"timeout": 60_000})  # milliseconds
    attempts = 6
    for attempt in range(1, attempts + 1):
        print(f"  asking {MODEL} ...", flush=True)
        time.sleep(5)  # the free tier limits the number of requests per minute
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=f"{build_context(chunks)}\n\nשאלה: {question}",
                config={
                    "system_instruction": SYSTEM,
                    "response_mime_type": "application/json",
                    "response_json_schema": Answer.model_json_schema(),
                },
            )
            break
        except (errors.APIError, httpx2.TransportError) as e:
            code = getattr(e, "code", None)
            if code not in (None, 429, 500, 503, 504) or attempt == attempts:
                raise
            print(f"  {code or type(e).__name__}, retrying in 20 seconds ({attempt}/{attempts - 1}) ...", flush=True)
            time.sleep(20)
    meta = response.usage_metadata
    usage = SimpleNamespace(
        input_tokens=meta.prompt_token_count or 0,
        output_tokens=(meta.candidates_token_count or 0) + (meta.thoughts_token_count or 0),
    )
    return Answer.model_validate_json(response.text), usage

def verify_citations(answer: Answer, chunks: list[Chunk]) -> list[Citation]:
    """Return the citations that are NOT backed by the chunks."""
    texts = {c.id: " ".join(c.text.split()) for c in chunks}
    bad = []
    for citation in answer.citations:
        quote = " ".join(citation.quote.split())
        if not quote or quote not in texts.get(citation.chunk_id, ""):
            bad.append(citation)
    return bad