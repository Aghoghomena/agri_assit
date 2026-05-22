import random
from typing import TypedDict

from langsmith import Client
from langsmith.schemas import Run, Example
from langsmith.evaluation import evaluate as ls_evaluate
from langchain_core.prompts import ChatPromptTemplate
from config import llm

client = Client()


class EvalResult(TypedDict):
    score:  int     # 1–5
    reason: str


_structured_llm = llm.with_structured_output(EvalResult)


def answer_relevance(run: Run, example: Example) -> dict:
    # Does the answer actually address the question that was asked?
    question = example.inputs["question"]
    answer   = run.outputs.get("answer", "")

    prompt = ChatPromptTemplate.from_template("""
    You are evaluating an agricultural AI assistant for Nigerian farmers.
    Given a QUESTION and an ANSWER, score how well the answer addresses the question.

    Question: {question}
    Answer:   {answer}

    Score on a scale of 1 to 5:
    1 — completely off-topic
    3 — partially answers the question
    5 — fully and directly answers the question

    Return a score (integer 1-5) and a one-sentence reason.
    """)

    result: EvalResult = (prompt | _structured_llm).invoke({"question": question, "answer": answer})
    return {"key": "answer_relevance", "score": result["score"], "comment": result["reason"]}


def answer_grounded(run: Run, example: Example) -> dict:
    # Is every claim in the answer grounded in the retrieved sources?
    answer  = run.outputs.get("answer", "")
    docs    = run.outputs.get("retrieved_docs", [])
    context = "\n\n".join(doc["text"] for doc in docs)

    prompt = ChatPromptTemplate.from_template("""
    You are evaluating an agricultural AI assistant for Nigerian farmers.
    Check that the ANSWER does not contain information outside the SOURCES provided.

    Sources: {context}
    Answer:  {answer}

    Score how grounded the answer is in the sources on a scale of 1 to 5:
    1 — answer contains claims not in the sources at all
    3 — answer is mostly grounded but has minor unsupported claims
    5 — every claim is directly traceable to the sources

    Return a score (integer 1-5) and a one-sentence reason.
    """)

    result: EvalResult = (prompt | _structured_llm).invoke({"context": context, "answer": answer})
    return {"key": "answer_grounded", "score": result["score"], "comment": result["reason"]}


def retrieval_relevance(run: Run, example: Example) -> dict:
    # How relevant are the retrieved chunks to the input question?
    question = example.inputs["question"]
    docs     = run.outputs.get("retrieved_docs", [])

    if not docs:
        return {"key": "retrieval_relevance", "score": 1, "comment": "No documents were retrieved."}

    chunks = "\n\n".join(
        f"[Chunk {i}] {doc['text'][:300]}"
        for i, doc in enumerate(docs, 1)
    )

    prompt = ChatPromptTemplate.from_template("""
    You are evaluating a retrieval system for an agricultural AI assistant serving Nigerian farmers.

    Farmer's Question: {question}
    Retrieved Chunks:  {chunks}

    Score how relevant the retrieved chunks are to the question on a scale of 1 to 5:
    1 — completely unrelated to the question
    2 — about cassava but do not address the specific question
    3 — partially address the question but key information is missing
    4 — mostly address the question with minor gaps
    5 — directly and fully address the question

    Return a score (integer 1-5) and a one-sentence reason.
    """)

    result: EvalResult = (prompt | _structured_llm).invoke({"question": question, "chunks": chunks})
    return {"key": "retrieval_relevance", "score": result["score"], "comment": result["reason"]}


def run_evaluation(
    target,
    dataset: list,
    name: str = "AgriAssist RAG Evaluation",
    experiment_prefix: str = "agriassist",
):
    dataset_name = f"{experiment_prefix}-{random.randint(1000, 9999)}"

    ls_dataset = client.create_dataset(dataset_name=dataset_name, description=name)
    client.create_examples(
        inputs=[ex["inputs"] for ex in dataset],
        outputs=[ex.get("outputs", {}) for ex in dataset],
        dataset_id=ls_dataset.id,
    )

    return ls_evaluate(
        target,
        data=dataset_name,
        evaluators=[answer_relevance, answer_grounded, retrieval_relevance],
        experiment_prefix=experiment_prefix,
        metadata={"experiment": name},
        max_concurrency=1,
    )



if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

    from agent import pipeline
    from evaluator.dataset import QUESTIONS

    dataset = [
        {"inputs": {"question": q["question"], "state": q["state"], "zone": q["zone"]}}
        for q in QUESTIONS
    ]

    print("🌱 AgriAssist — Running Evaluation")
    results = run_evaluation(pipeline.invoke, dataset=dataset)
    print(results)
