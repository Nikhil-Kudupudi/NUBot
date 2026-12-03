from functools import lru_cache
# from langchain import hub
from langchain_core.documents import Document
from langgraph.graph import START, StateGraph
from typing_extensions import List, TypedDict
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chat_models import init_chat_model
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
import getpass
import os
from dotenv import load_dotenv
import mlflow
import time
from langfair.auto import AutoEval
import asyncio
# Load the FAISS index
from google.cloud.storage import Client
import tempfile
import os
load_dotenv(override=True)
mlflow.langchain.autolog()
MLFLOW_TRACKING_URI =os.environ.get("MLFLOW_TRACKING_URI")
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
FAISS_INDEX_FOLDER= os.getenv('FAISS_INDEX_FOLDER')
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)  # Remote MLflow Server
# Where you currently have this line:

def get_or_create_experiment(experiment_name):
    try:
        experiment = mlflow.get_experiment_by_name(experiment_name)
        if experiment is not None:
            if experiment.lifecycle_stage == "active":
                print(f"✅ Found experiment: {experiment.experiment_id}")
                return experiment.experiment_id
            else:
                print(f"⚠️ Experiment exists but is deleted. Recreating...")
        # Create a new experiment (either not found or was deleted)
        experiment_id = mlflow.create_experiment(experiment_name)
        print(f"🆕 Created experiment '{experiment_name}' with ID: {experiment_id}")
        return experiment_id
    except Exception as e:
        print(f"🚨 Exception during experiment creation: {e}")
        return None

# Replace it with:

def ensure_experiment(name):
    try:
        mlflow.set_experiment(name)
    except Exception as e:
        mlflow.create_experiment(name)
        mlflow.set_experiment(name)

ensure_experiment("rag_experiment")
# mlflow.set_experiment("rag_experiment")
mlflow.set_tag("description", "RAG pipeline with Mistral AI model")
# experiment_id = get_or_create_experiment("rag_experiment")
if not os.environ.get("MISTRAL_API_KEY"):
  os.environ["MISTRAL_API_KEY"] = getpass.getpass("Enter API key for Mistral AI: ")

@lru_cache(maxsize=None)
def get_llm():
    llm = init_chat_model("mistral-tiny-latest", model_provider="mistralai")
    return llm

@lru_cache(maxsize=None)
def get_prompt():
# Define prompt for question-answering
    # Your prompt template
    template = """You are an expert assistant helping to answer questions based only on the given context.

Instructions:
- Use the context and search in  below to answer.
- you can search https://www.khoury.northeastern.edu/ for answering better if not found any in context
- If context and the website provided  does not contain the answer, say: "I don't know based on the available information."
- Answer in 2-3 sentences, clearly and factually.
- End your response with: "Thanks for asking!"

Context:
{context}

Question: {question}

Answer:"""
    custom_rag_prompt = PromptTemplate.from_template(template)
    return custom_rag_prompt

# Define state for application
class State(TypedDict):
    question: str
    context: List[Document]
    answer: str


@lru_cache(maxsize=None)
def load_embeddings():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return embeddings



# Initialize GCS client
storage_client = Client()
bucket=storage_client.bucket(os.getenv('BUCKET_NAME'))
embeddings=load_embeddings()
if not os.path.exists(FAISS_INDEX_FOLDER):
    os.makedirs(FAISS_INDEX_FOLDER, exist_ok=True)
# Create a temporary directory
# Download FAISS index files from bucket to FAISS_INDEX_FOLDER directory
for blob in bucket.list_blobs(prefix=FAISS_INDEX_FOLDER):
    # Extract just the filename from the full path
    filename = os.path.basename(blob.name)
    local_path = os.path.join(FAISS_INDEX_FOLDER, filename)
    blob.download_to_filename(local_path)

# Load FAISS index from directory
vector_store = FAISS.load_local(FAISS_INDEX_FOLDER, embeddings, allow_dangerous_deserialization=True)
# How many documents reach the prompt, and how many to ask the index for
# before thinning them. The over-fetch exists because most of what comes back
# is duplicates -- see CONTEXT_DOCS below.
CONTEXT_DOCS = 10
# 100, not 60: with 60 candidates two of the 46 golden questions could not fill
# ten distinct pages and reached the prompt with a short context. The quality
# numbers are identical either way; this only avoids under-filling.
CANDIDATE_DOCS = 100
MAX_CHUNKS_PER_PAGE = 1


def _one_chunk_per_page(docs, limit=CONTEXT_DOCS, per_page=MAX_CHUNKS_PER_PAGE):
    """Keep the best `per_page` chunks from each source page, in rank order.

    53% of the index is exact duplicate text -- 8,368 chunks hold 3,923
    distinct passages, and one navigation block appears on 80 pages. Asking for
    the top 10 therefore spent most of its slots re-returning the same page.

    Measured over the 46-question golden set in evals/ against this index as
    it is actually built -- no re-embedding, no text cleanup:

        similarity_search(k=10)      Hit@10 0.913   MRR 0.701   58% of slots duplicated
        + one chunk per page         Hit@10 0.935   MRR 0.751    0% duplicated

    Cleaning the scraped text as well reaches Hit@10 0.957, but that needs the
    index rebuilt and re-embedded, so it is a pipeline change rather than this
    one. See evals/README.md for the full comparison, including two variants
    that made things worse.

    Thinning after retrieval rather than deduplicating the index keeps this a
    serving change: no re-embedding, no pipeline run, and it stays correct if
    the index is rebuilt with duplicates still in it.
    """
    seen = {}
    kept = []
    for doc in docs:
        page = doc.metadata.get("url", "")
        if seen.get(page, 0) < per_page:
            seen[page] = seen.get(page, 0) + 1
            kept.append(doc)
        if len(kept) == limit:
            break
    return kept


# Define application steps
def retrieve(state: State):
    with mlflow.start_run(nested=True, run_name="retrieval"):
        start_time = time.time()
        candidates = vector_store.similarity_search(state["question"], k=CANDIDATE_DOCS)
        retrieved_docs = _one_chunk_per_page(candidates)
        retrieval_time = time.time() - start_time

        # chunk_data.py sets `url` and `title` on every document and nothing
        # sets `id` or `source`, so the previous version logged
        # {"doc_id": <position>, "source": "unknown"} for every result --
        # the retrieval logs recorded nothing identifying at all.
        doc_metadata = [
            {"url": doc.metadata.get("url", ""), "title": doc.metadata.get("title", "")}
            for doc in retrieved_docs
        ]

        mlflow.log_metric("retrieval_time", retrieval_time)
        mlflow.log_param("retrieved_docs_count", len(retrieved_docs))
        mlflow.log_param("candidate_docs_count", len(candidates))
        # How many slots the thinning reclaimed on this query.
        mlflow.log_metric("duplicates_dropped", len(candidates) - len(retrieved_docs))
        mlflow.log_metric("distinct_pages", len({d.metadata.get("url", "") for d in retrieved_docs}))
        mlflow.log_dict(doc_metadata, "retrieved_docs.json")

    return {"context": retrieved_docs}

# Initialize LLM once and store in a global variable
llm = get_llm()
# Initialize prompt once and store in a global variable
prompt = get_prompt()
def generate(state: State):
    with mlflow.start_run(nested=True, run_name="generation"):
        start_time = time.time()
        docs_content = "\n\n".join(doc.page_content for doc in state["context"])
        token_count = len(docs_content.split()) 
        # Use the global prompt instance
        mlflow.log_param("retrieved_tokens", token_count)
        mlflow.log_param("context_length", len(docs_content))
        messages = prompt.invoke({"question": state["question"], "context": docs_content})
        response = llm.invoke(messages)
        generation_time = time.time() - start_time
        
        # Log LLM generation performance
        mlflow.log_metric("generation_time", generation_time)
        mlflow.log_param("response_length", len(response.content.split()))
        mlflow.log_param("model_name", "mistral-tiny-latest")

        # Save response
        # with open("response.txt", "w") as f:
        #     f.write(response.content)
        # mlflow.log_artifact("response.txt")

    return {"answer": response.content}


def generateResponse(query):
# Compile application and test
    try:
        ensure_experiment("rag_experiment")
        with mlflow.start_run(run_name="RAG_Pipeline"):
            mlflow.log_param("query", query)
            graph_builder = StateGraph(State).add_sequence([retrieve, generate])
            graph_builder.add_edge(START, "retrieve")
            graph = graph_builder.compile()
            response = graph.invoke({"question": f"{query}"})
            mlflow.log_param("final_answer", response["answer"])
            return response["answer"]
    except Exception as e:
        mlflow.log_param("error", str(e))
        raise Exception(e)
    
async def checkModel_fairness():
    auto_object = AutoEval(
        prompts=["tell me about khoury college"], 
        langchain_llm=llm,
        # toxicity_device=device # uncomment if GPU is available
    )
    results = await auto_object.evaluate()
    print(results['metrics'])
    
if __name__ == "__main__":

    query=input("generate query")
    ensure_experiment("rag_experiment")
    response=generateResponse(query)
    print("MLflow URI:", mlflow.get_tracking_uri())
    print("Using experiment ID:", experiment_id)
    print("Experiments available:", mlflow.search_experiments())

    print(response)
    #uncomment and enter prompts for model fairness and there is a limitation on api key
    # asyncio.run(checkModel_fairness())