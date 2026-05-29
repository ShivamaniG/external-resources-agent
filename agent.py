import os
import sys
import json
import logging
import requests
from typing import List, Optional, Literal
from pathlib import Path

# Force stdout to UTF-8 so emoji/unicode prints work on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from pydantic import BaseModel, Field
from agno.agent import Agent
from agno.run.agent import RunOutput
from agno.models.openai import OpenAIChat
from agno.tools import Toolkit
from agno.tools.csv_toolkit import CsvTools
from dotenv import load_dotenv

# --- Configuration ---
load_dotenv()
logging.basicConfig(level=logging.INFO, format='%(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("ResourceAgent")

# --- 1. Pydantic Models ---

class LearningResource(BaseModel):
    id: str = Field(..., description="Unique identifier or Title hash")
    title: str = Field(..., description="Title of the resource")
    provider: str = Field(..., description="Source: YouTube, Coursera, or Google Books")
    resource_type: Literal["Video", "Course", "Book"] = Field(..., description="Format type")
    url: str = Field(..., description="Direct link")
    is_paid: bool = Field(False, description="True if payment is required")
    rating: Optional[float] = Field(None, description="Rating out of 5.0")
    reasoning: str = Field(..., description="Brief reason why this resource was selected")

class LearningResponse(BaseModel):
    topic: str = Field(..., description="The main topic searched")
    summary: str = Field(..., description="Executive summary of the learning path")
    resources: List[LearningResource] = Field(..., description="List of normalized resources")

# --- 2. Toolkits ---

class YouTubeToolkit(Toolkit):
    def __init__(self, api_key: Optional[str] = None):
        super().__init__(name="youtube_tool")
        self.api_key = api_key
        self.register(self.search_videos)

    def search_videos(self, query: str, max_results: int = 4) -> str:
        """Search YouTube for video tutorials on a topic.
        
        Args:
            query: The search query for YouTube videos
            max_results: Maximum number of results to return
        Returns:
            JSON string with video results
        """
        if self.api_key:
            return self._api_search(query, max_results)
        return self._ddg_fallback(query, max_results)

    def _api_search(self, query: str, max_results: int) -> str:
        try:
            from googleapiclient.discovery import build
            youtube = build('youtube', 'v3', developerKey=self.api_key)
            resp = youtube.search().list(
                q=query, part='snippet', maxResults=max_results, type='video', safeSearch='moderate'
            ).execute()
            
            return json.dumps([{
                "title": item['snippet']['title'],
                "url": f"https://www.youtube.com/watch?v={item['id']['videoId']}",
                "channel": item['snippet']['channelTitle']
            } for item in resp.get('items', [])])
        except Exception as e:
            logger.warning(f"YouTube API failed, switching to fallback: {e}")
            return self._ddg_fallback(query, max_results)

    def _ddg_fallback(self, query: str, max_results: int) -> str:
        try:
            from ddgs import DDGS
            search_term = f"{query} youtube video tutorial"
            results = []
            with DDGS() as ddgs:
                for r in ddgs.text(search_term, max_results=max_results + 3):
                    if "youtube.com/watch" in r.get('href', ''):
                        results.append({
                            "title": r.get('title'),
                            "url": r.get('href'),
                            "description": r.get('body')
                        })
                        if len(results) >= max_results:
                            break
            return json.dumps(results) if results else json.dumps({"message": "No YouTube results found"})
        except Exception as e:
            return json.dumps({"error": f"Search failed: {e}"})


class GoogleBooksToolkit(Toolkit):
    def __init__(self):
        super().__init__(name="book_tool")
        self.register(self.search_books)

    def search_books(self, query: str, max_results: int = 3) -> str:
        """Search Google Books for books on a topic.
        
        Args:
            query: The search query for books
            max_results: Maximum number of results to return
        Returns:
            JSON string with book results
        """
        try:
            url = f"https://www.googleapis.com/books/v1/volumes?q={query}&maxResults={max_results}"
            resp = requests.get(url, timeout=10)
            if resp.status_code != 200:
                return json.dumps({"error": "API Error"})
            
            books = []
            for item in resp.json().get('items', []):
                info = item.get('volumeInfo', {})
                books.append({
                    "title": info.get('title'),
                    "authors": info.get('authors', []),
                    "rating": info.get('averageRating'),
                    "url": info.get('previewLink')
                })
            return json.dumps(books)
        except Exception as e:
            return json.dumps({"error": str(e)})


class CourseraToolkit(Toolkit):
    def __init__(self, csv_path: str):
        super().__init__(name="coursera_tool")
        self.csv_path = Path(csv_path)
        self.csv_engine = None
        self.table_name = None
        
        if self.csv_path.exists():
            self.csv_engine = CsvTools(csvs=[self.csv_path])
            self.table_name = self.csv_path.stem
            self.register(self.get_schema)
            self.register(self.run_query)
        else:
            logger.warning(f"CSV not found: {csv_path}")

    def get_schema(self) -> str:
        """Get the column names and structure of the Coursera CSV database.
        Call this first to understand the table structure before writing SQL.
        
        Returns:
            String with column names
        """
        if not self.csv_engine:
            return "Database unavailable."
        return self.csv_engine.get_columns(csv_name=self.table_name)

    def run_query(self, sql_query: str) -> str:
        """Execute a SQL query against the Coursera database.
        
        Args:
            sql_query: Valid SQL query. Table name is 'coursera_utf8'.
        Returns:
            Query results as string
        """
        if not self.csv_engine:
            return "Database unavailable."
        
        try:
            return self.csv_engine.query_csv_file(
                csv_name=self.table_name,
                sql_query=sql_query
            )
        except Exception as e:
            logger.error(f"Query failed: {e}")
            return json.dumps({"error": str(e)})

# --- Agent Factory ---

def create_agent(csv_path: str, youtube_key: Optional[str] = None) -> Agent:
    tools = [
        YouTubeToolkit(api_key=youtube_key),
        GoogleBooksToolkit(),
        CourseraToolkit(csv_path=csv_path)
    ]

    # Local Gemma 4 via LM Studio — OpenAI-compatible API
    llm_base_url = os.getenv("LLM_BASE_URL", "http://localhost:1234/v1")
    llm_api_key = os.getenv("LLM_API_KEY", "lm-studio")
    llm_model = os.getenv("LLM_MODEL", "google/gemma-4-e2b")

    # NOTE: LM Studio cannot combine tool-calling with structured output
    # ("Cannot combine structured output constraints with lazy grammar").
    # So `output_schema` is OFF here. The agent returns markdown/text;
    # the LearningResource model is retained only as a documentation hint.
    return Agent(
        model=OpenAIChat(
            id=llm_model,
            api_key=llm_api_key,
            base_url=llm_base_url,
        ),
        tools=tools,
        description="Expert Learning Aggregator",
        instructions=[
            "1. If the topic contains multiple concepts (e.g. 'data science using python'), split it into separate search queries for each key term (e.g. 'data science', 'python').",
            "2. Search all sources: YouTube (video), Google Books (book), Coursera CSV (course).",
            "3. For Coursera:",
            "   - First call 'get_schema' to see available columns.",
            "   - Then call 'run_query' with a valid SQL query using table name 'coursera_utf8'.",
            "   - Use ILIKE for case-insensitive matching",
            "   - Example: SELECT * FROM 'coursera_utf8' WHERE Coursename ILIKE '%python%' LIMIT 5",
            "4. Return up to 10 high-quality resources mixed across types.",
            "5. Format your final answer as a clear markdown list. For each item include: title, type (Video/Course/Book), URL, and a 1-line reason it was selected.",
        ],
        debug_mode=True,
    )


# --- Execution ---

if __name__ == "__main__":
    YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY")
    CSV_PATH = "coursera_utf8.csv"

    try:
        agent = create_agent(CSV_PATH, YOUTUBE_API_KEY)
        
        user_query = "Best resources to learn Python for Data Science"
        print(f"\n[SEARCH] {user_query}\n")

        response: RunOutput = agent.run(user_query)

        print("\n" + "=" * 70)
        print("AGENT RESPONSE")
        print("=" * 70)
        print(response.content)
        print("=" * 70)

    except Exception as e:
        logger.exception(f"Process failed: {e}")