# STEP 1 : Setup Pydantic Models (Schema Validation)

from pydantic import BaseModel
from typing import List
from fastapi import FastAPI, HTTPException
from ai_agent import get_ai_agent_response


# Request schema
class RequestState(BaseModel):
    model_name: str
    model_provider: str
    system_prompt: str
    messages: List[str]
    allow_search: bool


ALLOWED_MODEL_NAMES = [
    "llama3-70b-8192",
    "mixtral-8x7b-32768",
    "llama-3.3-70b-versatile",
    "gpt-4o-mini",
    "gpt-4"
]

app = FastAPI(title="LangGraph AI Agent with Tavily Search")


# STEP 2 : Chat Endpoint
@app.post("/chat")
def chat_endpoint(request: RequestState):

    # Validate model_name
    if request.model_name not in ALLOWED_MODEL_NAMES:
        raise HTTPException(status_code=400, detail="Invalid model name.")

    llm_id = request.model_name
    provider = request.model_provider
    system_prompt = request.system_prompt
    allow_search = request.allow_search

    # Extract last user message (string directly)
    query = request.messages[-1]

    # Call AI Agent
    response = get_ai_agent_response(
        query=query,
        use_search=allow_search,
        llm_model=llm_id,
        provider=provider,
        custom_system_prompt=system_prompt
    )

    return {"response": response}


# STEP 3 : Run Uvicorn  
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=9999)
