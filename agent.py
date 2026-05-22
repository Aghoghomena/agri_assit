import random
from datetime import datetime

from langgraph.graph import StateGraph, END
from langchain_core.prompts import ChatPromptTemplate

from state import AgriAssistState
from config import llm, cfg
from retriever import MultiRetriever, Reranker
from knowledge_base.nigeria_context import NIGERIA_ZONES, get_zone_context
from climate import get_climate_data, format_climate_for_prompt

retriever = MultiRetriever()
reranker  = Reranker()


def classify_query(state: AgriAssistState) -> AgriAssistState:
    print("--- Node: Classify Query ---")

    prompt = ChatPromptTemplate.from_template("""
    You are an expert in cassava farming in Nigeria and West Africa.
    Classify the following question into ONE of these categories:

    - disease_diagnosis : question about identifying a cassava disease
    - pest_management   : question about pests attacking cassava
    - farming_advice    : question about planting, soil, spacing, season
    - variety_selection : question about which cassava variety to grow
    - post_harvest      : question about storage, processing after harvest
    - general           : anything else about cassava

    Question: {question}

    Reply with ONLY the category name, nothing else.
    """)

    chain = prompt | llm
    result = chain.invoke({"question": state["question"]})
    question_type = result.content.strip().lower()

    print(f"    Question type: {question_type}")
    return {**state, "question_type": question_type}


def enrich_query(state: AgriAssistState) -> AgriAssistState:
    print("--- Node: Enrich Query ---")

    loc_state = random.choice(list(NIGERIA_ZONES.keys()))
    ctx       = get_zone_context(loc_state)
    zone      = ctx["zone"]

    # April-October is wet season across most of Nigeria; otherwise dry
    month  = datetime.now().month
    season = "wet" if 4 <= month <= 10 else "dry"

    climate_data    = get_climate_data(loc_state)
    climate_context = format_climate_for_prompt(loc_state)

    enriched = state["question"]
    enriched += f" {loc_state} Nigeria."
    enriched += f" {zone} farming zone."
    enriched += f" {season} season."
    enriched += " Cassava disease management."

    print(f"    State={loc_state}  Zone={zone}  Season={season}")
    print(f"    Climate condition: {climate_data.get('condition', 'unknown')}")
    print(f"    Enriched: {enriched}")
    return {**state, "location_state": loc_state, "zone": zone,
            "season": season, "enriched_query": enriched,
            "climate_data": climate_data, "climate_context": climate_context}


def multi_retrieve(state: AgriAssistState) -> AgriAssistState:
    print("--- Node: Multi-Embedder Retrieval ---")

    query = state.get("enriched_query") or state["question"]
    top_k_candidates = cfg["retrieval"]["top_k_candidates"] * 2

    ranked_lists = [
        r.search(query, top_k=top_k_candidates)
        for r in retriever.retrievers.values()
    ]

    print(f"    Got {len(ranked_lists)} ranked lists")
    return {**state, "ranked_lists": ranked_lists}


def rrf_merge_node(state: AgriAssistState) -> AgriAssistState:
    print("--- Node: RRF Merge ---")

    top_k = cfg["retrieval"]["top_k_final"]
    merged = retriever.rrf_merge(state["ranked_lists"], top_k=top_k)

    print(f"    Merged to {len(merged)} docs via RRF")
    return {**state, "retrieved_docs": merged}


def rerank_node(state: AgriAssistState) -> AgriAssistState:
    print("--- Node: Rerank ---")

    reranked = reranker.rerank(state["question"], state["retrieved_docs"])

    print(f"    Reranked to {len(reranked)} docs")
    return {**state, "retrieved_docs": reranked}


def summarise_docs(state: AgriAssistState) -> AgriAssistState:
    print("--- Node: Summarise Docs ---")

    docs = state["retrieved_docs"]
    chunks = "\n\n".join(
        f"[Source {i}: {doc['source']}]\nURL: {doc.get('url', '')}\n{doc['text']}"
        for i, doc in enumerate(docs, 1)
    )

    prompt = ChatPromptTemplate.from_template("""
    You are a text compressor. Your ONLY job is to shorten each source below without changing its meaning.

    Strict rules — follow exactly:
    - Use ONLY words and facts that appear in the source text. Do not add, infer, or rephrase with new information.
    - Keep every symptom, cause, treatment, variety name, and step that is in the source.
    - Keep each summary to 3-4 sentences maximum.
    - Preserve the source label exactly as given e.g. [Source 1: <title>]
    - Preserve the URL on its own line directly after the label.

    Sources:
    {chunks}

    Summaries:
    """)

    result = (prompt | llm).invoke({"chunks": chunks})
    
    # Store the compressed text back into the same doc structure
    summarised = [dict(doc) for doc in docs]
    lines = result.content.strip().split("\n\n")
    for i, doc in enumerate(summarised):
        if i < len(lines):
            doc["text"] = lines[i].lstrip(f"[{i+1}]").strip()

    print(f"    Summarised {len(summarised)} docs")
    return {**state, "summarised_docs": summarised}


def generate_answer(state: AgriAssistState) -> AgriAssistState:
    print("--- Node: Answer Generation ---")

    context_parts = []
    sources = []

    docs = state.get("summarised_docs") or state["retrieved_docs"]
    for i, doc in enumerate(docs, 1):
        context_parts.append(
            f"[Source {i}] {doc['source']}\n"
            f"URL: {doc.get('url', '')}\n"
            f"{doc['text']}"
        )
        src = doc["source"]
        if doc.get("url"):
            src += f" — {doc['url']}"
        sources.append(src)

    context = "\n\n---\n\n".join(context_parts)

    prompt = ChatPromptTemplate.from_template("""
    You are an expert agricultural advisor specialising in cassava farming
    in Nigeria and West Africa. Answer the farmer's question using ONLY
    the research sources provided below.

    Rules:
    - Cite sources by number e.g. [Source 1], [Source 2]
    - If the answer is not in the sources, say:
      "I don't have enough information in my knowledge base to answer this"
    - Give practical, actionable advice suited to Nigerian farmers
    - Use simple clear language — the farmer may not be technical
    - For disease questions: include symptoms, cause, and treatment
    - For farming advice: include specific steps
    - Use the climate context to tailor advice to current weather conditions

    Question Type: {question_type}
    Farmer's Question: {question}

    {climate_context}

    Research Sources:
    {context}

    Answer:
    """)

    chain = prompt | llm
    result = chain.invoke({
        "question":        state["question"],
        "question_type":   state.get("question_type", "general"),
        "climate_context": state.get("climate_context") or "",
        "context":         context,
    })

    print(f"    Answer generated: {result.content[:100]}...")
    return {**state, "answer": result.content.strip(), "sources": sources}


def build_cassava_rag():
    graph = StateGraph(AgriAssistState)

    graph.add_node("classify_query",      classify_query)
    graph.add_node("enrich_query",        enrich_query)
    graph.add_node("retrieve",            multi_retrieve)
    graph.add_node("rrf_merge",           rrf_merge_node)
    graph.add_node("rerank",              rerank_node)
    graph.add_node("summarise_retrieved", summarise_docs)
    graph.add_node("generate_answer",     generate_answer)

    graph.add_edge("classify_query",      "enrich_query")
    graph.add_edge("enrich_query",        "retrieve")
    graph.add_edge("retrieve",            "rrf_merge")
    graph.add_edge("rrf_merge",           "rerank")
    graph.add_edge("rerank",              "summarise_retrieved")
    graph.add_edge("summarise_retrieved", "generate_answer")
    graph.add_edge("generate_answer",     END)

    graph.set_entry_point("classify_query")
    return graph.compile()


pipeline = build_cassava_rag()
try:
    pipeline.get_graph().draw_mermaid_png(output_file_path="agriassistv5.png")
    print("\nGraph saved as agriassistv5.png")
except Exception as e:
    print(f"\nCould not save PNG: {e}")

def ask(question: str) -> None:
    print(f"\nQuestion: {question}")
    print("-" * 60)
    result = pipeline.invoke({"question": question})
    print("\n" + "=" * 60)
    print("ANSWER:")
    print(result["answer"])
    print("\nSOURCES:")
    for source in result["sources"]:
        print(f"  • {source}")
    print("=" * 60)


if __name__ == "__main__":
    print("AgriAssist — Cassava Farming Advisor")
    print("Type your question and press Enter. Enter 'quit' to exit.\n")

    while True:
        try:
            question = input("Your question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not question:
            continue
        if question.lower() in {"quit", "exit", "q"}:
            print("Goodbye.")
            break

        ask(question)
