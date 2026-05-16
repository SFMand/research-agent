import os
from typing import Literal
import arxiv

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Command
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode


load_dotenv()

@tool
def web_search(query: str) -> str:
  """Searches the web for the given query and returns the result titles and PDF links to research papers."""
  client = arxiv.Client()
  search = arxiv.Search(query,max_results=5, sort_by=arxiv.SortCriterion.LastUpdatedDate)
  results= client.results(search)
  
  output = []
  for i, result in enumerate(results):
    output.append(f"\n{i + 1}: {result.title}, Summary: {result.summary}, PDF Link: {result.pdf_url}")
    
  return f"Results for '{query}':\n" + "\n".join(output) 
  
@tool
def read_url(url: str):
  """Reads the content of a PDF URL and returns it as text."""
  pass

@tool
def write_file(file_name: str, content: str) -> str:
  """Writes a markdown file with the research results.
    file_name: the topic as a filename (e.g. 'quantum_computing')
    content: the full markdown content to write"""  
  
  with open(f"{file_name}.md", "w") as file:
    file.write(content)
  
    
  return f"{file_name}.md was created successfully"




tools = [web_search, read_url, write_file]
tool_node = ToolNode(tools)

llm = ChatOpenAI(model="gpt-4o",
                 api_key= os.getenv("GITHUB_TOKEN"),
                 base_url=os.getenv("GITHUB_API_URL")).bind_tools(tools)

def call_llm_node(state: MessagesState):
  response = llm.invoke(state["messages"])
  return {"messages": [response]}

def should_continue(state: MessagesState):
  last_message = state["messages"][-1]
  if last_message.tool_calls:
    return "tools"  
  return END

graph = StateGraph(MessagesState)
graph.add_node("llm", call_llm_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "llm")
graph.add_conditional_edges("llm", should_continue)
graph.add_edge("tools", "llm")

app = graph.compile()

user_topic = input("Enter topic to be researched")

result = app.invoke({
    "messages": [SystemMessage(content="""You are a research agent specialising in academic papers.
When given a topic:
1. Call web_search to find relevant papers
2. Summarise the findings clearly with titles, summaries, and PDF links
3. Call write_file to save the results as a markdown report
Always call write_file as your final action before finishing."""),
                 HumanMessage(content=f"Research the latest papers on {user_topic}")]
})

print(result["messages"][-1].content)



