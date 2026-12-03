"""Zero-shot prompt templates for CodeLlama-13B-Instruct (Sec. IV-D)."""
from __future__ import annotations


def excerpt(text: str, query: str | None, chars: int) -> str:
    """The sentences of a document most relevant to the query, in document order, within
    `chars` (a blind prefix can cut off the decisive sentence of a long passage)."""
    text = " ".join((text or "").split())
    if len(text) <= chars or not query:
        return text[:chars]
    from backend.core import text as T
    from backend.retrieval.fusion import query_coverage
    sents = T.sentences(text) or [text]
    order = sorted(range(len(sents)), key=lambda i: (-query_coverage(query, sents[i]), i))
    keep, used = set(), 0
    for i in order:
        s = sents[i]
        if used + len(s) > chars and keep:
            continue
        keep.add(i)
        used += len(s) + 1
        if used >= chars:
            break
    return " ".join(sents[i] for i in sorted(keep))[: chars + 120]


def evidence_block(evs, limit: int = 6, chars: int = 350, query: str | None = None) -> str:
    """Numbered evidence for the LLM: title and text only.  Retrieval metadata (source
    type, fusion weight) is deliberately withheld so the model reasons about content,
    not about how the evidence was retrieved; items arrive already ordered by w_i."""
    lines = []
    for i, e in enumerate(evs[:limit], 1):
        text = excerpt(e.text, query, chars).rstrip()
        lines.append(f"[{i}] {e.title}: {text}" if e.title and not text.startswith(e.title) else f"[{i}] {text}")
    return "\n".join(lines) or "(no evidence)"


def cot_answer(q: str, evs, task_type: str, focus: str = "") -> str:
    fmt = ("The final answer must be exactly yes or no." if task_type == "boolean" else
           "The final answer must be only the short answer span (a name, date, number or short phrase), not a sentence.")
    extra = f"\nHelpful sub-questions: {focus}" if focus else ""
    return (f"Evidence:\n{evidence_block(evs, query=q)}\n\nQuestion: {q}{extra}\n\n"
            f"Think step by step using only the evidence, citing [n]. If the evidence is insufficient, say so. {fmt}\n"
            f"Format:\nReasoning: <two to four short sentences>\nAnswer: <answer>")


def tot_thought(q: str, evs, path: list[str], branch: int) -> str:
    prev = "\n".join(f"Step {i + 1}: {p}" for i, p in enumerate(path)) or "(none)"
    return (f"Evidence:\n{evidence_block(evs)}\n\nQuestion: {q}\nReasoning so far:\n{prev}\n\n"
            f"Propose reasoning step option #{branch + 1}: ONE new sentence that moves toward the answer, "
            f"grounded in the evidence. Output only the sentence.")


def tot_final(q: str, evs, path: list[str], task_type: str) -> str:
    return cot_answer(q, evs, task_type, focus=" ".join(path))


def plan(q: str) -> str:
    return f"Decompose the question into at most 3 simpler sub-questions, one per line.\nQuestion: {q}"


def decompose(text: str) -> str:
    return ("Break the following response into short, self-contained atomic factual claims about the world, one "
            "per line, prefixed with '- '. State each fact directly (never 'the evidence says' or 'the question "
            f"asks'), resolve pronouns, and do not add new information.\n\nResponse:\n{text}")


def cove_question(claim: str) -> str:
    return ("Write one direct factual question (who/what/which/when/where/how many) whose answer is the key fact "
            "of this claim. Do not reveal the claimed answer, and do not mention 'the claim' or 'the evidence'. "
            f"Output '1. <question>'.\nClaim: {claim}")


def cove_answer(question: str, evs) -> str:
    return (f"Evidence:\n{evidence_block(evs, 3, 300, query=question)}\n\nAnswer the question independently in one short sentence "
            f"using only the evidence. If the evidence does not say, answer 'unknown'.\nQuestion: {question}\nAnswer:")


def cove_cloze(masked: str, evs) -> str:
    return (f"Evidence:\n{evidence_block(evs, 3, 300, query=masked)}\n\nUsing only the evidence, fill in the blank "
            f"(___) with the missing word(s). If the evidence does not say, answer 'unknown'.\n"
            f"Sentence: {masked}\nAnswer:")


def critique(q: str, answer: str, evs) -> str:
    return (f"Evidence:\n{evidence_block(evs, 6, query=q)}\n\nQuestion: {q}\nProposed answer: {answer}\n"
            "Critically check whether the answer is supported. End with 'Verdict: SUPPORTED' or 'Verdict: UNSUPPORTED'.")


def code_gen(prompt: str, evs, feedback: str = "") -> str:
    fb = f"\nPrevious attempt failed:\n{feedback}\nFix the problem." if feedback else ""
    return (f"Relevant code knowledge:\n{evidence_block(evs, 5, 600)}\n\n"
            f"Complete the following Python function. Return the full function in a ```python block.\n\n"
            f"{prompt}{fb}")


def repair(buggy: str, evs, language: str, feedback: str = "") -> str:
    fb = f"\nTest feedback:\n{feedback}" if feedback else ""
    return (f"Known bug patterns:\n{evidence_block(evs, 5, 400)}\n\n"
            f"The following {language} program contains a single-line bug. Produce the fixed program in a "
            f"```{language} block, changing as little as possible.\n\n```{language}\n{buggy}\n```{fb}")


def refine_answer(q: str, evs, failed_claims: list[str], task_type: str) -> str:
    fc = "\n".join(f"- {c}" for c in failed_claims)
    return (cot_answer(q, evs, task_type) +
            f"\n\nThe following statements from a previous attempt could not be verified; do not repeat them "
            f"unless the new evidence supports them:\n{fc}")


# ------------------------------------------------- 30 s response budget (CPU)
# Short prompts: on a CPU, CodeLlama-13B reads ~20 prompt tokens/s, so every 100 prompt tokens
# cost ~5 s.  The fixed instruction comes FIRST so that Ollama's KV cache reuses it across
# questions; the answer line comes first in the output so a deadline cut still leaves an answer.
BUDGET_INSTRUCTION = ("Answer the question using only the numbered evidence. Reply in exactly two lines:\n"
                      "Answer: <answer>\nBecause: <the fact from the evidence that decides the answer, "
                      "one sentence of at most 20 words>\n")


def budget_answer(q: str, evs, task_type: str, items: int = 3, chars: int = 200,
                  failed_claims: list[str] | None = None, explain: bool = False) -> str:
    fmt = ("The answer must be exactly yes or no." if task_type == "boolean" else
           "The answer must be one short factual sentence that restates what the evidence says, or 'unknown'." if explain else
           "The answer must be a short span (a name, date, number or short phrase), or 'unknown'.")
    fc = ("\nDo not repeat these unverified statements unless the evidence supports them: " +
          "; ".join(failed_claims)) if failed_claims else ""
    return (f"{BUDGET_INSTRUCTION}{fmt}\n\nEvidence:\n{evidence_block(evs, items, chars, query=q)}{fc}\n\n"
            f"Question: {q}")


def budget_code(prompt: str, evs, items: int = 1, chars: int = 300) -> str:
    return (f"Complete the following Python function. Return only the full function in a ```python block, "
            f"without explanation.\n\nRelevant code knowledge:\n{evidence_block(evs, items, chars)}\n\n{prompt}")


def budget_repair(buggy: str, evs, language: str, items: int = 1, chars: int = 250) -> str:
    # the program comes first and the fix must keep its name: with the evidence first, CodeLlama tended
    # to return the code of the bug-pattern example instead of fixing this program
    return (f"Fix the single-line bug in this {language} program. Keep the same function name and signature, "
            f"change as little as possible, and return only the fixed program in a ```{language} block.\n\n"
            f"```{language}\n{buggy}\n```\n\nA known bug pattern that may help:\n{evidence_block(evs, items, chars)}")
