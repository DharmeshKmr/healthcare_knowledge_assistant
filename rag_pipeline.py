import os
from typing import AsyncGenerator, Dict, List, Tuple
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

CHROMA_DIR = os.getenv("CHROMA_DIR", "vectorstore")
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-2.5-flash")
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "sentence_transformer").lower()
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)

# Number of chunks to retrieve per response mode
MODE_TOP_K: Dict[str, int] = {
    "Concise": 4,
    "Comprehensive": 6,
    "Detailed": 8,
}

# Prompt instructions tailored to the three requested response modes
MODE_INSTRUCTIONS: Dict[str, str] = {
    "Concise": (
        "Provide a CONCISE, high-yield clinical answer.\n"
        "- Use strictly 3 to 5 short, crisp bullet points.\n"
        "- Lead with the most actionable clinical takeaway.\n"
        "- Avoid unnecessary background or repetition."
    ),
    "Comprehensive": (
        "Provide a COMPREHENSIVE, well-organized clinical answer.\n"
        "- Format the entire response using clean bullet points grouped under clear bold headings "
        "(e.g., **Overview**, **Mechanism / Pathophysiology**, **Clinical Management / Pharmacology**, **Key Precautions**).\n"
        "- Balance thoroughness with scannability so a clinician can read it quickly."
    ),
    "Detailed": (
        "Provide a DETAILED, textbook-grade medical explanation.\n"
        "- Format the entire response using structured bullet points and sub-bullets under clear bold headings "
        "(e.g., **Definition & Etiology**, **Pathophysiology / Mechanism of Action**, **Clinical Presentation & Diagnosis**, "
        "**Treatment Pathways & Pharmacology**, **Adverse Effects, Contraindications & Monitoring**, **Clinical Pearls**).\n"
        "- Include specific mechanisms, pathways, drug classes, and nuances present in the retrieved context."
    ),
}

# Maximum number of past user/assistant message pairs to keep in memory
MAX_HISTORY_TURNS = 6


def get_embeddings():
    """Return either local Sentence Transformer embeddings (free) or Gemini embeddings (free tier)."""
    if EMBEDDING_PROVIDER == "gemini":
        model_name = os.getenv("EMBEDDING_MODEL", "models/text-embedding-004")
        return GoogleGenerativeAIEmbeddings(model=model_name)

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def get_llm(streaming: bool = True) -> ChatGoogleGenerativeAI:
    """Initialize the Gemini Flash LLM with low temperature for factual medical responses."""
    return ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        temperature=0.2,
        streaming=streaming,
    )


def load_vectorstore(chroma_dir: str = CHROMA_DIR) -> Chroma:
    """Load the persisted ChromaDB vector store from disk."""
    embeddings = get_embeddings()
    return Chroma(
        collection_name="healthcare_knowledge",
        embedding_function=embeddings,
        persist_directory=chroma_dir,
    )


def format_history(chat_history: List[Tuple[str, str]]) -> List:
    """Convert recent (user, assistant) tuples into LangChain message objects."""
    trimmed = chat_history[-MAX_HISTORY_TURNS:]
    messages = []
    for user_msg, ai_msg in trimmed:
        messages.append(HumanMessage(content=user_msg))
        messages.append(AIMessage(content=ai_msg))
    return messages


def format_docs(docs: List[Document]) -> str:
    """Format retrieved chunks as clean text without exposing raw PDF filenames."""
    return "\n\n---\n\n".join(doc.page_content.strip() for doc in docs)

    # """Format retrieved chunks with explicit source filename and page labels."""
    # formatted_chunks = []
    # for idx, doc in enumerate(docs, start=1):
    #     source = doc.metadata.get("source", "Unknown Document")
    #     page = doc.metadata.get("page", "N/A")
    #     content = doc.page_content.strip()
    #     formatted_chunks.append(
    #         f"[Source {idx}: {source} | Page {page}]\n{content}"
    #     )
    # return "\n\n---\n\n".join(formatted_chunks)


async def contextualize_query(
    question: str, chat_history: List[Tuple[str, str]]
) -> str:
    """Rewrite a follow-up question into a standalone search query using conversation memory."""
    if not chat_history:
        return question

    rewrite_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Given the conversation history and the latest medical question, "
                "rewrite the latest question so it is completely self-contained for document search. "
                "Do NOT answer the question. Return only the standalone question.",
            ),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{question}"),
        ]
    )

    chain = rewrite_prompt | get_llm(streaming=False) | StrOutputParser()
    standalone_query = await chain.ainvoke(
        {
            "chat_history": format_history(chat_history),
            "question": question,
        }
    )
    return standalone_query.strip()


def retrieve_documents(
    vectorstore: Chroma, query: str, mode: str = "Comprehensive"
) -> List[Document]:
    """Retrieve the top-K most relevant medical textbook chunks from ChromaDB."""
    top_k = MODE_TOP_K.get(mode, 6)
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": top_k},
    )
    return retriever.invoke(query)


async def stream_rag_response(
    question: str,
    docs: List[Document],
    chat_history: List[Tuple[str, str]],
    mode: str = "Comprehensive",
) -> AsyncGenerator[str, None]:
    """Stream a bulleted, source-grounded medical answer from Gemini Flash."""
    mode_rule = MODE_INSTRUCTIONS.get(mode, MODE_INSTRUCTIONS["Comprehensive"])
    context_text = format_docs(docs)

    system_template = (
        "You are the **Healthcare Knowledge Assistant**, an evidence-based clinical and pharmacology AI.\n"
        "Answer the user's question strictly using the Retrieved Medical Context below and the conversation history.\n\n"
        "### Response Style ({mode} Mode)\n"
        "{mode_rule}\n\n"
        "### Strict Rules\n"
        "- ALWAYS present your answer in clean, well-structured **bullet points** (never long walls of prose).\n"
        "- Do NOT include inline source citations, PDF filenames, or page numbers inside the bullet points.\n"
        # "- Cite the source inline where relevant using the format `(Source: <Filename>, p. <Page>)`.\n"
        "- If the retrieved context does not contain enough information to answer safely, state clearly in a bullet point "
        "what is missing rather than guessing or fabricating clinical facts.\n"
        "- Keep medical terminology accurate, clear, and clinically meaningful.\n\n"
        "### Retrieved Medical Context\n"
        "{context}"
    )

    qa_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_template),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{question}"),
        ]
    )

    chain = qa_prompt | get_llm(streaming=True) | StrOutputParser()

    async for token in chain.astream(
        {
            "mode": mode,
            "mode_rule": mode_rule,
            "context": context_text,
            "chat_history": format_history(chat_history),
            "question": question,
        }
    ):
        yield token
