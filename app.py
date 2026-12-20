import os
from pathlib import Path
import chainlit as cl
from chainlit.input_widget import Select

from rag_pipeline import (
    CHROMA_DIR,
    contextualize_query,
    load_vectorstore,
    retrieve_documents,
    stream_rag_response,
)

# Load the ChromaDB vector store once when the server starts
VECTORSTORE = load_vectorstore(CHROMA_DIR) if Path(CHROMA_DIR).exists() else None


@cl.set_chat_profiles
async def chat_profiles():
    """Define the three response depth profiles on the Chainlit welcome screen."""
    return [
        cl.ChatProfile(
            name="Concise",
            markdown_description=(
                "**Rapid Point-of-Care Mode** — 3 to 5 crisp bullet points "
                "for fast clinical takeaways."
            ),
        ),
        cl.ChatProfile(
            name="Comprehensive",
            markdown_description=(
                "**Balanced Clinical Mode** — Organized bulleted sections covering "
                "overview, mechanism, management, and precautions."
            ),
            default=True,
        ),
        cl.ChatProfile(
            name="Detailed",
            markdown_description=(
                "**In-Depth Textbook Mode** — Exhaustive structured bullets covering "
                "pathophysiology, diagnosis, pharmacology, contraindications, and pearls."
            ),
        ),
    ]


@cl.set_starters
async def set_starters():
    """Provide clickable starter cards on the welcome screen for instant exploration."""
    return [
        cl.Starter(
            label="Clinical Guideline Lookup",
            message="Summarize the first-line diagnostic criteria and treatment approach for essential hypertension.",
        ),
        cl.Starter(
            label="Pharmacology Mechanism",
            message="Explain the mechanism of action, clinical uses, and adverse effects of ACE inhibitors.",
        ),
        cl.Starter(
            label="Disease & Treatment Overview",
            message="Outline the pathophysiology and management principles of Type 2 Diabetes Mellitus.",
        ),
        cl.Starter(
            label="Pharmacokinetics Basics",
            message="What are the key pharmacokinetic principles governing drug absorption, distribution, and bioavailability?",
        ),
    ]


@cl.on_chat_start
async def on_chat_start():
    """Initialize conversation memory and interactive mode settings for each chat session."""
    selected_profile = cl.user_session.get("chat_profile") or "Comprehensive"
    cl.user_session.set("response_mode", selected_profile)
    cl.user_session.set("chat_history", [])

    # Expose a live Settings widget so users can switch response depth mid-conversation
    await cl.ChatSettings(
        [
            Select(
                id="response_mode",
                label="Response Detail Level",
                values=["Concise", "Comprehensive", "Detailed"],
                initial_value=selected_profile,
            )
        ]
    ).send()

    # Warn gracefully if the knowledge base has not been indexed yet
    if VECTORSTORE is None:
        await cl.Message(
            content=(
                "**Knowledge base not found.** Please place your medical PDFs inside the "
                "`data/` folder and run `python ingest.py` to build the vector store, then restart the app."
            )
        ).send()


@cl.on_settings_update
async def on_settings_update(settings: dict):
    """Update the active response mode whenever the user changes the Settings dropdown."""
    new_mode = settings.get("response_mode", "Comprehensive")
    cl.user_session.set("response_mode", new_mode)
    await cl.Message(
        content=f"Response mode updated to **{new_mode}**. Ask your next medical question!"
    ).send()


@cl.on_message
async def on_message(message: cl.Message):
    """Handle incoming user queries with conversational memory, RAG retrieval, and streamed bulleted answers."""
    if VECTORSTORE is None:
        await cl.Message(
            content="Please run `python ingest.py` first to index your medical PDFs into ChromaDB."
        ).send()
        return

    question = message.content.strip()
    mode = cl.user_session.get("response_mode", "Comprehensive")
    chat_history = cl.user_session.get("chat_history", [])

    # Step 1: Contextualize follow-up query using memory & retrieve relevant chunks
    async with cl.Step(name=f"Searching Medical Knowledge ({mode} Mode)", type="retrieval") as step:
        standalone_query = await contextualize_query(question, chat_history)
        docs = retrieve_documents(VECTORSTORE, standalone_query, mode=mode)
        step.input = standalone_query
        step.output = f"Retrieved {len(docs)} relevant passages from indexed medical literature."

    # Step 2: Prepare clickable side-panel source elements for evidence verification
    source_elements = []
    source_names = []
    for idx, doc in enumerate(docs, start=1):
        source_file = doc.metadata.get("source", "Medical Source")
        page_num = doc.metadata.get("page", "N/A")
        label = f"Source {idx}: {source_file} (p. {page_num})"
        source_names.append(label)
        source_elements.append(
            cl.Text(name=label, content=doc.page_content.strip(), display="side")
        )

    # Step 3: Stream the bulleted answer token-by-token to the Chainlit UI
    response_msg = cl.Message(content="", elements=source_elements)
    await response_msg.send()

    full_answer = ""
    async for token in stream_rag_response(
        question=question,
        docs=docs,
        chat_history=chat_history,
        mode=mode,
    ):
        full_answer += token
        await response_msg.stream_token(token)

    # Append a compact source reference footer linking the side-panel excerpts
    if source_names:
        footer = "\n\n**Referenced Sources:** " + " | ".join(source_names)
        await response_msg.stream_token(footer)

    await response_msg.update()

    # Step 4: Save the turn to session memory for follow-up questions
    chat_history.append((question, full_answer))
    cl.user_session.set("chat_history", chat_history)
