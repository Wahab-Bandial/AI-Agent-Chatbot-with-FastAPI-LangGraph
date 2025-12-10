# if you don't use pipenv uncomment the following:
# from dotenv import load_dotenv
# load_dotenv()


# Step 1: Setup UI with Streamlit (model provider, model, system prompt, web_search, query)
import streamlit as st
import requests

st.set_page_config(page_title="LangGraph Agent UI", layout="centered")
st.title("AI Chatbot Agents")
st.write("Create and Interact with the AI Agents!")


# Step 2: Setup UI Components
system_prompt = st.text_area(
    "Define your AI Agent: ",
    height=70,
    placeholder="Type your system prompt here..."
)

MODEL_NAMES_GROQ = ["llama-3.3-70b-versatile", "mixtral-8x7b-32768", "llama3-70b-8192"]
MODEL_NAMES_OPENAI = ["gpt-4o-mini", "gpt-4"]

provider = st.radio("Select Provider:", ("Groq", "OpenAI"))

if provider == "Groq":
    selected_model = st.selectbox("Select Groq Model:", MODEL_NAMES_GROQ)
elif provider == "OpenAI":
    selected_model = st.selectbox("Select OpenAI Model:", MODEL_NAMES_OPENAI)

allow_web_search = st.checkbox("Allow Web Search")

user_query = st.text_area(
    "Enter your query: ",
    height=150,
    placeholder="Ask Anything!"
)

API_URL = "http://127.0.0.1:9999/chat"


# Step 3: Connect with Backend via API
if st.button("Ask Agent!"):
    if user_query.strip():
        # Create payload
        payload = {
            "model_name": selected_model,
            "model_provider": provider.lower(),
            "system_prompt": system_prompt,
            "messages": [user_query],
            "allow_search": allow_web_search
        }

        # Send request to backend
        try:
            response = requests.post(API_URL, json=payload)
            
            if response.status_code == 200:
                response_data = response.json()
                
                if "error" in response_data:
                    st.error(f"❌ {response_data['error']}")
                else:
                    st.subheader("Agent Response")
                    st.markdown(f"**Final Response:** {response_data.get('response', 'No response')}")
            else:
                st.error(f"❌ Backend Error: {response.status_code}")
                st.error(response.text)
        
        except requests.exceptions.ConnectionError:
            st.error("❌ Cannot connect to backend. Make sure backend.py is running on http://127.0.0.1:9999")
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
    else:
        st.warning("⚠️ Please enter a query before asking!")
