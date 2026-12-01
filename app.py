"""
New Hire Helper: An AI-Powered Onboarding Chatbot for Workplace Policy Retrieval
Course: Artificial Intelligence for Human-Computer Interactions (MSAI-631-B01)
Institution: University of the Cumberlands
Group 4: Jose Martinez, Nicole Gray, Robert Selders, Vishal Kumar Nelgi, Yoshitaa Gundala

Implements a local, zero-cost onboarding policy assistant using:
- Gradio conversational UI (with example prompts, source/section attribution, and clear/reset)
- Sentence embeddings retrieval (sentence-transformers / all-MiniLM-L6-v2 with cosine similarity)
  plus a lightweight lexical/TF fallback if sentence-transformers or Hub weights are unavailable
- Optional conversational phrasing via Qwen2.5-0.5B-Instruct (or flan-t5-small) with grounded
  FAQ fallback so policy facts stay anchored to verified onboarding entries

Credits for reused code (extended by Group 4 as described in our Source Code document):
- Gradio Blocks/Chatbot/Examples usage: Gradio documentation, https://www.gradio.app/docs
- SentenceTransformer loading and encode(): sentence-transformers documentation, https://sbert.net
- transformers pipeline() for optional rewording: Hugging Face Transformers documentation,
  https://huggingface.co/docs/transformers
- Cosine similarity: standard formula, computed with NumPy when available
"""

import math
import gradio as gr

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
    ST_AVAILABLE = True
except ImportError:
    ST_AVAILABLE = False

try:
    from transformers import pipeline
    HF_GEN_AVAILABLE = True
except ImportError:
    HF_GEN_AVAILABLE = False

# Verified workplace policy & onboarding FAQ dataset with handbook/section attribution
POLICY_FAQ_ENTRIES = [
    {
        "id": "POL-01",
        "topic": "First-Day Arrival & Parking",
        "section": "Onboarding Guide - Section 1.2: Campus Arrival & Visitor/Employee Parking",
        "question": "Where do I park and where do I go on my first day?",
        "answer": (
            "New hires should park in the designated Employee North Lot (Display temporary badge "
            "or check in at Security), then enter through the Main Reception Lobby to pick up an "
            "ID badge and meet HR/Onboarding at 8:30 AM."
        ),
    },
    {
        "id": "POL-02",
        "topic": "Dress Code & Workplace Attire",
        "section": "Employee Handbook - Section 2.4: Dress Code & Professional Appearance",
        "question": "What is the dress code for on-site and hybrid workdays?",
        "answer": (
            "Standard workplace attire is business casual for office/hybrid days, with closed-toe "
            "shoes required in operational or facility areas. Specific role uniforms or safety gear "
            "are reviewed during onboarding if applicable to your department."
        ),
    },
    {
        "id": "POL-03",
        "topic": "Time Off & Leave Requests",
        "section": "Employee Handbook - Section 4.1: PTO, Sick Leave & Time-Off Procedures",
        "question": "How do I request time off or ask about taking a day off?",
        "answer": (
            "I cannot approve leave requests directly, but time-off requests are submitted in the "
            "HR timekeeping portal ahead of time and reviewed/approved by your direct manager. "
            "For urgent same-day absences or sick leave, follow your team's call-out procedure and "
            "notify your manager as early as possible."
        ),
    },
    {
        "id": "POL-04",
        "topic": "IT Setup, Accounts & Support Contacts",
        "section": "Onboarding Guide - Section 1.5: IT Accounts, Equipment & Help Desk",
        "question": "Who do I contact for laptop issues, logins, or HR questions?",
        "answer": (
            "For account lockouts, email/MFA setup, or hardware/laptop issues, contact the IT "
            "Service Desk. For benefits, payroll, tax forms, or policy questions, contact Human "
            "Resources (HR) or your onboarding buddy/supervisor."
        ),
    },
    {
        "id": "POL-05",
        "topic": "Remote & Hybrid Onboarding",
        "section": "Onboarding Guide - Section 3.1: Remote & Hybrid Work Setup",
        "question": "What should remote new hires complete during their first week?",
        "answer": (
            "Remote new hires should verify VPN/SSO access, confirm work hours and check-in times "
            "with their manager, review intranet policy documents, and complete assigned compliance "
            "and security modules."
        ),
    },
]

EMBEDDING_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
GEN_MODEL_CANDIDATES = []  # turned off: Qwen changed policy meaning in testing
# To turn rewording back on: ["Qwen/Qwen2.5-0.5B-Instruct", "google/flan-t5-small"]
SIMILARITY_THRESHOLD = 0.25

_embedder = None
_faq_embeddings = None
_retrieval_mode = "Not initialized"  # FIX: was "Lexical Fallback...", which stopped MiniLM from ever loading
_generator = None
_gen_mode = "Grounded Policy Retrieval Only (No Generator Loaded)"


def _tokenize(text: str) -> set:
    cleaned = "".join(ch.lower() if ch.isalnum() or ch.isspace() else " " for ch in text)
    return {tok for tok in cleaned.split() if len(tok) > 2}


def _cosine_sim(a, b) -> float:
    if NUMPY_AVAILABLE:
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        return float(np.dot(a, b) / denom) if denom > 0 else 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return (dot / (norm_a * norm_b)) if (norm_a * norm_b) > 0 else 0.0


def init_retriever():
    """Load all-MiniLM-L6-v2 embeddings if available; fall back to lexical overlap."""
    global _embedder, _faq_embeddings, _retrieval_mode
    if _faq_embeddings is not None or _retrieval_mode.startswith("Lexical Fallback"):
        return _embedder, _faq_embeddings, _retrieval_mode

    if not ST_AVAILABLE:
        _retrieval_mode = "Lexical Fallback (sentence-transformers not installed)"
        return None, None, _retrieval_mode

    try:
        _embedder = SentenceTransformer(EMBEDDING_MODEL_ID)
        corpus = [
            f"{item['topic']} {item['question']} {item['answer']}" for item in POLICY_FAQ_ENTRIES
        ]
        _faq_embeddings = _embedder.encode(corpus, normalize_embeddings=True)
        _retrieval_mode = f"Semantic Embeddings ({EMBEDDING_MODEL_ID})"
        return _embedder, _faq_embeddings, _retrieval_mode
    except Exception:
        _retrieval_mode = "Lexical Fallback (Offline / Embedding Model Unavailable)"
        return None, None, _retrieval_mode


def retrieve_policy_match(query: str):
    """Return (best_entry, score, retrieval_mode) for the user query."""
    embedder, faq_embs, mode = init_retriever()
    q_clean = query.strip().lower()

    # Handle ambiguous 'parking lot' prompt cleanly
    if "parking lot" in q_clean and ("where do i go" in q_clean or "where" in q_clean):
        for entry in POLICY_FAQ_ENTRIES:
            if entry["id"] == "POL-01":
                return entry, 0.90, mode

    if embedder is not None and faq_embs is not None:
        try:
            q_emb = embedder.encode([query], normalize_embeddings=True)[0]
            best_idx = 0
            best_score = -1.0
            for idx, doc_emb in enumerate(faq_embs):
                score = _cosine_sim(q_emb, doc_emb)
                if score > best_score:
                    best_score = score
                    best_idx = idx
            return POLICY_FAQ_ENTRIES[best_idx], round(best_score, 3), mode
        except Exception:
            pass

    # Lexical token overlap fallback
    q_tokens = _tokenize(query)
    best_entry = None
    best_score = 0.0
    for entry in POLICY_FAQ_ENTRIES:
        doc_tokens = _tokenize(f"{entry['topic']} {entry['question']} {entry['answer']}")
        if not q_tokens or not doc_tokens:
            continue
        overlap = len(q_tokens & doc_tokens) / max(1, len(q_tokens))
        if overlap > best_score:
            best_score = overlap
            best_entry = entry
    return best_entry, round(best_score, 3), "Lexical Fallback"


def load_optional_generator():
    """Optionally load a lightweight open-source model for conversational phrasing."""
    global _generator, _gen_mode
    if _generator is not None or "Unavailable" in _gen_mode or "not installed" in _gen_mode:
        return _generator, _gen_mode

    if not HF_GEN_AVAILABLE:
        _gen_mode = "Grounded FAQ Text (transformers not installed)"
        return None, _gen_mode

    for model_id in GEN_MODEL_CANDIDATES:
        try:
            task = "text2text-generation" if "flan-t5" in model_id else "text-generation"
            _generator = pipeline(task, model=model_id)
            _gen_mode = f"Optional Paraphraser ({model_id})"
            return _generator, _gen_mode
        except Exception:
            continue

    _gen_mode = "Grounded FAQ Text (Local/Offline Mode)"
    return None, _gen_mode


def format_grounded_reply(user_message: str):
    """Retrieve verified policy entry, optionally phrase conversationally, and cite source section."""
    entry, score, r_mode = retrieve_policy_match(user_message)

    if entry is None or score < SIMILARITY_THRESHOLD:
        return (
            "I could not find a high-confidence match in the onboarding FAQ for that question. "
            "To avoid guessing or sharing unverified policy details, please check with Human "
            "Resources (for policies, leave, or benefits) or the IT Service Desk (for accounts "
            "and equipment), or ask about parking/arrival, dress code, time off, or IT/HR contacts.\n\n"
            f"*(Retrieval: {r_mode} | Top Score: {score})*"
        )

    grounded_text = entry["answer"]
    gen, g_mode = load_optional_generator()

    if gen is not None:
        prompt = (
            f"Rewrite the policy answer clearly and concisely without changing facts.\n"
            f"Policy Fact: {grounded_text}\n"
            f"Question: {user_message.strip()}\n"
            f"Answer:"
        )
        try:
            if "flan-t5" in g_mode:
                out = gen(prompt, max_new_tokens=110, do_sample=False)
                candidate = out[0].get("generated_text", "").strip()
            else:
                out = gen(
                    prompt,
                    max_new_tokens=80,
                    do_sample=False,
                    pad_token_id=gen.tokenizer.eos_token_id,
                )
                raw = out[0].get("generated_text", "")
                candidate = raw.split("Answer:")[-1].strip() if "Answer:" in raw else ""
            if candidate and len(candidate) > 15:
                grounded_text = candidate
        except Exception:
            pass

    return (
        f"{grounded_text}\n\n"
        f"**Source:** *{entry['section']}* ({entry['id']})\n"
        f"*(Retrieval: {r_mode} | Score: {score} | Mode: {g_mode})*"
    )


def chat_turn(user_message: str, history: list):
    if not user_message or not user_message.strip():
        return history, ""
    reply = format_grounded_reply(user_message.strip())
    updated = list(history) + [
        {"role": "user", "content": user_message.strip()},
        {"role": "assistant", "content": reply},
    ]
    return updated, ""


def build_app():
    with gr.Blocks(title="New Hire Helper Chatbot") as demo:
        gr.Markdown("# New Hire Helper: Workplace Policy & Onboarding Chatbot")
        gr.Markdown(
            "Ask everyday onboarding questions about parking/arrival, dress code, time-off requests, "
            "or IT/HR support. Responses are grounded in verified onboarding policy entries with source citations."
        )

        chatbot = gr.Chatbot(label="New Hire Helper Chat", height=360, type="messages")  # FIX: Gradio 4/5 default to "tuples"
        msg_box = gr.Textbox(
            label="Your Question",
            placeholder="Example: I'm in the parking lot. Where do I go? or Can I take Friday off?",
        )

        with gr.Row():
            send_btn = gr.Button("Send", variant="primary")
            clear_btn = gr.Button("Clear Chat")

        gr.Examples(
            examples=[
                ["I'm in the parking lot. Where do I go?"],
                ["Can I take Friday off?"],
                ["What is the dress code for on-site and hybrid workdays?"],
                ["Who do I contact for laptop issues or HR questions?"],
            ],
            inputs=msg_box,
        )

        send_btn.click(fn=chat_turn, inputs=[msg_box, chatbot], outputs=[chatbot, msg_box])
        msg_box.submit(fn=chat_turn, inputs=[msg_box, chatbot], outputs=[chatbot, msg_box])
        clear_btn.click(fn=lambda: ([], ""), inputs=None, outputs=[chatbot, msg_box])

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(server_name="127.0.0.1", server_port=7860, share=False)
