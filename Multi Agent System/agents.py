from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from tools import web_search, scrape_url

load_dotenv()

# ==========================
# Model Setup
# ==========================
llm = ChatMistralAI(
    model="mistral-large-latest",   # or mistral-small-latest
    temperature=0
)

# ==========================
# Search Agent
# ==========================
def build_search_agent():
    return create_agent(
        model=llm,
        tools=[web_search]
    )

# ==========================
# Reader Agent
# ==========================
def build_reader_agent():
    return create_agent(
        model=llm,
        tools=[scrape_url]
    )

# ==========================
# Writer Chain
# ==========================
writer_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an expert research writer. Write clear, structured and insightful reports."
    ),
    (
        "human",
        """Write a detailed research report on the topic below.

Topic:
{topic}

Research Gathered:
{research}

Structure the report as:

1. Introduction

2. Key Findings
- Minimum 3 well-explained points

3. Conclusion

4. Sources
- List every URL found in the research.

Be factual, detailed and professional.
"""
    ),
])

writer_chain = writer_prompt | llm | StrOutputParser()

# ==========================
# Critic Chain
# ==========================
critic_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a strict research reviewer. Give honest and constructive feedback."
    ),
    (
        "human",
        """Review the report below.

Report:
{report}

Respond exactly in this format:

Score: X/10

Strengths:
- ...
- ...

Areas to Improve:
- ...
- ...

One line verdict:
...
"""
    ),
])

critic_chain = critic_prompt | llm | StrOutputParser()