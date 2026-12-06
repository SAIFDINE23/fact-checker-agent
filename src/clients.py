from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch

from src.settings import MAX_SEARCH_RESULTS, MODEL_NAME

llm = ChatGoogleGenerativeAI(model=MODEL_NAME, temperature=0)
search_tool = TavilySearch(max_results=MAX_SEARCH_RESULTS)
