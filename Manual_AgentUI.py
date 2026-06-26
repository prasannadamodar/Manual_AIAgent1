from dotenv import load_dotenv
load_dotenv()

import os
import requests
import streamlit as st

from tavily import TavilyClient

from langchain.tools import tool
from langchain_mistralai import ChatMistralAI
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage
)

# -------------------------------------------------------
# Streamlit Page Config
# -------------------------------------------------------

st.set_page_config(
    page_title="🌍 City Intelligence Agent",
    page_icon="🌍",
    layout="wide"
)

# -------------------------------------------------------
# Weather Tool
# -------------------------------------------------------

@tool
def get_weather(city: str) -> str:
    """
    Get current weather of a city.
    """

    API_KEY = os.getenv("OPENWEATHER_API_KEY")

    if not API_KEY:
        return "❌ OPENWEATHER_API_KEY not found."

    url = (
        f"https://api.openweathermap.org/data/2.5/weather"
        f"?q={city}&appid={API_KEY}&units=metric"
    )

    response = requests.get(url)
    data = response.json()

    if str(data.get("cod")) != "200":
        return f"❌ {data.get('message','Unable to fetch weather')}"

    temp = data["main"]["temp"]
    feels = data["main"]["feels_like"]
    humidity = data["main"]["humidity"]
    desc = data["weather"][0]["description"]

    return f"""
🌤 Weather in {city}

Temperature : {temp}°C

Feels Like : {feels}°C

Humidity : {humidity}%

Condition : {desc.title()}
"""


# -------------------------------------------------------
# Tavily Client
# -------------------------------------------------------

tavily_client = TavilyClient(
    api_key=os.getenv("TAVILY_API_KEY")
)

print("✅ Tavily Connected")

# -------------------------------------------------------
# News Tool
# -------------------------------------------------------

@tool
def get_news(city: str) -> str:
    """
    Get latest news about a city.
    """

    response = tavily_client.search(
        query=f"Latest news in {city}",
        search_depth="basic",
        max_results=3
    )

    results = response.get("results", [])

    if not results:
        return f"No latest news found for {city}."

    news = []

    for article in results:

        title = article.get("title", "No Title")

        url = article.get("url", "")

        snippet = article.get("content", "")

        news.append(
            f"""
📰 {title}

{snippet[:180]}...

🔗 {url}
"""
        )

    return "\n\n".join(news)


# -------------------------------------------------------
# LLM
# -------------------------------------------------------

llm = ChatMistralAI(
    model="mistral-small-2506"
)

tools = {
    "get_weather": get_weather,
    "get_news": get_news
}

llm = llm.bind_tools(
    [get_weather, get_news]
)
print("✅ LLM Loaded Successfully")

# -------------------------------------------------------
# Session State
# -------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

# -------------------------------------------------------
# Sidebar
# -------------------------------------------------------

with st.sidebar:

    st.title("⚙ Agent")

    st.success("Model : Mistral Small")

    st.success("🌤 Weather Tool")

    st.success("📰 News Tool")

    st.divider()

    if st.button("🗑 Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# -------------------------------------------------------
# Header
# -------------------------------------------------------

st.title("🌍 City Intelligence Agent")

st.caption(
    "Weather + News AI Agent powered by Mistral AI, LangChain, OpenWeather & Tavily"
)

st.divider()

# -------------------------------------------------------
# Display Previous Chat Messages
# -------------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# -------------------------------------------------------
# Chat Input
# -------------------------------------------------------

user_prompt = st.chat_input(
    "Ask me about weather or latest news..."
)


# -------------------------------------------------------
# User sends a message
# -------------------------------------------------------

if user_prompt:

    # Show user message
    with st.chat_message("user"):
        st.markdown(user_prompt)

    # Save for UI
    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_prompt
        }
    )

    # LangChain conversation
    conversation = []

    # Convert Streamlit history to LangChain Messages
    for msg in st.session_state.messages:

        if msg["role"] == "user":
            conversation.append(
                HumanMessage(content=msg["content"])
            )

        elif msg["role"] == "assistant":
            conversation.append(
                AIMessage(content=msg["content"])
            )

    # -------------------------------------------------------
    # Assistant Message Starts
    # -------------------------------------------------------

    with st.chat_message("assistant"):

        status = st.status(
            "🤖 Thinking...",
            expanded=True
        )
        while True:

            try:
                result = llm.invoke(conversation)

            except Exception as e:
                status.error(f"❌ {e}")
                break

            

            conversation.append(result)

            # -------------------------------------------------
            # If LLM wants to call a tool
            # -------------------------------------------------

            if result.tool_calls:

                status.write("🧠 Agent is deciding which tool to use...")

                for tool_call in result.tool_calls:

                    tool_name = tool_call["name"]

                    status.write(f"⚡ Calling {tool_name}...")

                    tool_result = tools[tool_name].invoke(tool_call["args"])

                    status.write(f"✅ `{tool_name}` completed.")

                    conversation.append(
                        ToolMessage(
                            content=tool_result,
                            tool_call_id=tool_call["id"]
                        )
                    )

                continue

            # -------------------------------------------------
            # Final Response
            # -------------------------------------------------

            else:

                status.update(
                    label="✅ Response Ready",
                    state="complete",
                    expanded=False
                )

                response_placeholder = st.empty()
                response_placeholder.markdown(result.content)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": result.content
                    }
                )

                break

