# ========================================
# ai_agent.py  (Fully Working)
# ========================================

# Step 1: Setup API Keys
import os
from dotenv import load_dotenv

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")


# Step 2: Models
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI


# Step 3: Tavily Tool (Structured)
from pydantic import BaseModel, Field
from langchain.tools import StructuredTool
from langchain_community.tools.tavily_search import TavilySearchResults
from langgraph.prebuilt import create_react_agent

tavily = TavilySearchResults(api_key=TAVILY_API_KEY, max_results=3)

# Pydantic schema for the tool input
class TavilyInput(BaseModel):
    query: str = Field(description="Search query for Tavily")


# Wrapper function used by StructuredTool
def tavily_function(query: str):
    return tavily.run(query)


# Create tool compatible with LangGraph
search_tool = StructuredTool(
    name="tavily_search",
    description="Search the web using Tavily Search API.",
    func=tavily_function,
    args_schema=TavilyInput,
)


# Step 4: Safe Output Handler
def extract_last_message(resp):
    """
    Safely extracts the last message from agent response.
    Handles AIMessage, dict, AddableValuesDict formats.
    """
    msgs = resp.get("messages", None)

    # If messages missing, treat entire response as list
    if msgs is None:
        msgs = resp

    last_msg = msgs[-1]

    # AIMessage object → use .content
    if hasattr(last_msg, "content"):
        return last_msg.content

    # dict → ["content"]
    if isinstance(last_msg, dict):
        return last_msg.get("content", "")

    # fallback
    return str(last_msg)


# Step 5: Main Agent Function
def get_ai_agent_response(
    query: str,
    use_search: bool = True,
    llm_model: str = "llama-3.3-70b-versatile",
    provider: str = "groq",
    custom_system_prompt: str = None
) -> str:
    """
    Get response from AI Agent with LangGraph ReAct pattern.
    
    Args:
        query (str): The user query/question
        use_search (bool): Whether to enable web search (default: True)
        llm_model (str): LLM model to use (default: llama-3.3-70b-versatile)
        provider (str): LLM provider - "groq" or "openai" (default: "groq")
        custom_system_prompt (str): Custom system prompt (optional)
    
    Returns:
        str: The agent's text response
    """
    # Use custom or default system prompt
    system_prompt = custom_system_prompt or """
You are a smart AI assistant.
Use the tavily_search tool when you need real-time information.
Answer clearly and concisely.
"""
    
    # Initialize LLM based on provider
    if provider.lower() == "groq":
        llm = ChatGroq(
            model=llm_model,
            api_key=GROQ_API_KEY
        )
    elif provider.lower() == "openai":
        llm = ChatOpenAI(
            model=llm_model,
            api_key=OPENAI_API_KEY
        )
    else:
        raise ValueError(f"Unsupported provider: {provider}. Use 'groq' or 'openai'.")
    
    # Create agent with or without search tool
    tools = [search_tool] if use_search else []
    
    agent = create_react_agent(
        model=llm,
        tools=tools,
        state_modifier=system_prompt
    )
    
    # Create state with user query
    state = {
        "messages": [
            {"role": "user", "content": query}
        ]
    }
    
    # Invoke agent and extract response
    response = agent.invoke(state)
    final_answer = extract_last_message(response)
    
    return final_answer


# ========== EXAMPLE USAGE ==========
if __name__ == "__main__":
    # Example: Call the agent function with Groq
    user_query = "Tell me the trends in crypto current?"
    
    # Using Groq
    print("\n" + "="*50)
    print("Using Groq Provider:")
    print("="*50)
    response = get_ai_agent_response(
        query=user_query,
        use_search=True,
        llm_model="llama-3.3-70b-versatile",
        provider="groq"
    )
    print(response)
    
     #Using OpenAI (uncomment to use)
    print("\n" + "="*50)
    print("Using OpenAI Provider:")
    print("="*50)
    response = get_ai_agent_response(
        query=user_query,
        use_search=True,
        llm_model="gpt-4",
        provider="openai"
    )
    print(response)
