import os
from langchain_openai import ChatOpenAI
from langchain_community.agent_toolkits.load_tools import load_tools
from langchain.agents import (
    AgentType,
    AgentExecutor,
    create_react_agent,
)
from langchain import hub
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")

llm = ChatOpenAI(model="gpt-3.5-turbo", api_key=OPENAI_API_KEY, verbose=True)
tools = load_tools(["ddg-search", "wikipedia"], llm=llm)

prompt = hub.pull("hwchase17/react")
agent = create_react_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, prompt=prompt, verbose=True)

query = """
Vou viajar para o Rio de Janeiro. Quero saber sobre as atrações turísticas da cidade. Quero um roteiro de 5 dias. Quero saber sobre os melhores restaurantes da cidade.
"""

result = agent_executor.invoke({"input": query})
print(result)
