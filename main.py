import os
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from agent import summariser_agent

app = FastAPI(title="ADK Summariser Agent")

session_service = InMemorySessionService()
runner = Runner(
    agent=summariser_agent,
    app_name="summariser",
    session_service=session_service,
)

class SummariseRequest(BaseModel):
    text: str

class SummariseResponse(BaseModel):
    summary: str

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/summarise", response_model=SummariseResponse)
async def summarise(req: SummariseRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="text cannot be empty")

    session = session_service.create_session(
        app_name="summariser", user_id="api_user"
    )
    message = types.Content(
        role="user",
        parts=[types.Part(text=req.text)]
    )

    result_text = ""
    async for event in runner.run_async(
        user_id="api_user",
        session_id=session.id,
        new_message=message,
    ):
        if event.is_final_response() and event.content:
            for part in event.content.parts:
                if part.text:
                    result_text += part.text

    if not result_text:
        raise HTTPException(status_code=500, detail="Agent returned no response")

    return SummariseResponse(summary=result_text)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    uvicorn.run("main:app", host="0.0.0.0", port=port)