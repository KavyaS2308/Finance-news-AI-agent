import logging
import google.cloud.logging
from google.adk.agents.llm_agent import Agent
from google.adk.agents.sequential_agent import SequentialAgent
from google.adk.tools.tool_context import ToolContext

import google.auth
import google.auth.transport.requests
import google.oauth2.id_token

cloud_logging_client = google.cloud.logging.Client()
cloud_logging_client.setup_logging()

from yahoo_fin import news

# Greet user and save their prompt
def add_prompt_to_state(
    tool_context: ToolContext, prompt: str
) -> dict[str, str]:
    """Saves the user's initial prompt to the state."""
    tool_context.state["PROMPT"] = prompt
    logging.info(f"[State updated] Added to PROMPT: {prompt}")
    return {"status": "success"}

def get_yahoo_financial_news(top_n=5, ticker="AAPL"):
    articles = news.get_yf_rss(ticker)
    
    news_text = ""
    for article in articles[:top_n]:
        news_text += article['title'] + "\n"
        if article.get('summary'):
            news_text += article['summary'] + "\n\n"

    return news_text

def fetch_news(tool_context: ToolContext) -> dict:
    news_text = get_yahoo_financial_news()
    tool_context.state["news_text"] = news_text
    return {"news_text": news_text}

# Financial news summarizer agent
summarizer_agent = Agent(
    model='gemini-2.5-flash',
    name='summarizer_agent',
    description='Summarizes financial news',
    instruction=("""
        You are a financial news summarizer.
        Summarize the given financial text in 2-4 sentences.
        Highlight key points: company, event, and impact.
        """
    ),
    tools = [fetch_news],
    output_key="news_data"
)

# QA agent to answer your queries
qa_agent = Agent(
    model='gemini-2.5-flash',
    name='qa_agent',
    description='Answers questions based on financial text',
    instruction=("""
        You are a financial question-answering assistant.
        Answer ONLY based on the provided text from NEWS_DATA.
        Be concise and do not make up information.
        
        NEWS_DATA:
        {news_data}
        """
    ),
)

#workflow agent
finance_workflow = SequentialAgent(
    name="finance_workflow",
    description="The main workflow for handling a user's request about a Financial news and queries.",
    sub_agents=[
        summarizer_agent,
        qa_agent
    ]
)

root_agent = Agent(
    model='gemini-2.5-flash',
    name='root_agent',
    description='The entry for Finance news and qa.',
    instruction=("""
    Let the user know you will help them learn about Finance.
    - When the user responds, use the 'add_prompt_to_state' tool to save their response.
    After using the tool, transfer control to the 'finance_workflow' agent.
    """),
    tools=[add_prompt_to_state],
    sub_agents=[finance_workflow]
)

