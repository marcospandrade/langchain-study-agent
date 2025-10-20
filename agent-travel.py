import os
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.agent_toolkits.load_tools import load_tools
from langchain.agents import (
    AgentExecutor,
    create_react_agent,
)
from langchain import hub
from dotenv import load_dotenv
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import Chroma
import bs4
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
llm = ChatOpenAI(model="gpt-3.5-turbo", api_key=OPENAI_API_KEY, verbose=True)

# query = """
# Vou viajar para o Rio de Janeiro capital. Quero saber sobre as atrações turísticas da cidade. Quero um roteiro de 5 dias. Do dia 05 de fevereiro de 2026 até o dia 10 de fevereiro de 2026.
# """


def researchAgent(query: str, llm):
    tools = load_tools(["ddg-search", "wikipedia"], llm=llm)
    prompt = hub.pull("hwchase17/react")
    agent = create_react_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
    web_context = agent_executor.invoke({"input": query})
    return web_context["output"]


def load_data():
    loader = WebBaseLoader(
        web_paths=["https://www.dicasdeviagem.com/rio-de-janeiro/"],
        bs_kwargs=dict(
            parse_only=bs4.SoupStrainer(class_=("postcontentwrap", "title entry-title"))
        ),
    )
    docs = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)
    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=OpenAIEmbeddings(api_key=os.getenv("OPENAI_API_KEY")),
    )
    retriever = vectorstore.as_retriever()
    return retriever


def get_relevant_docs(query: str):
    retriever = load_data()
    relevant_docs = retriever.invoke(query)
    return relevant_docs


def supervisorAgent(query, llm, web_context, relevant_docs):
    prompt_template = """
    Você é o agente supervisor. Você é dado uma query, um contexto web, e documentos relevantes.
    Você precisa retornar um plano completo para um itinerário de viagem.
    O plano deve incluir:
    - As datas da viagem
    - Destinos turísticos principais a serem visitados
    - As atividades turísticas a serem feitas
    - Os restaurantes a serem visitados e link do instagram do restaurante.
    - O orçamento estimado para a viagem. Explique como você chegou a este valor.
    Você deve usar o contexto web e os documentos relevantes para criar o plano.
    Contexto web: {web_context}
    Documentos relevantes: {relevant_docs}
    Query: {query}
    Assistente: 
    """

    prompt = PromptTemplate.from_template(prompt_template)
    chain = prompt | llm
    response = chain.invoke(
        {
            "web_context": web_context,
            "relevant_docs": relevant_docs,
            "query": query,
        }
    )
    return response


def getResponse(query, llm):
    web_context = researchAgent(query, llm)
    relevant_docs = get_relevant_docs(query)
    response = supervisorAgent(query, llm, web_context, relevant_docs)
    return response


def lambda_handler(event, context):
    query = event.get("question")
    response = getResponse(query, llm)
    return {"statusCode": 200, "body": response}


# print(getResponse(query, llm).content)
