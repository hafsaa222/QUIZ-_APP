import json
import re
import time

import streamlit as st
from groq import AuthenticationError, BadRequestError, Groq, NotFoundError, RateLimitError
from pypdf import PdfReader

# ---------------------------------------------------------------- page setup
st.set_page_config(page_title="PDF Quiz Generator", page_icon="📝", layout="centered")

MODEL = "openai/gpt-oss-120b"
MAX_CHARS = 20_000  # Groq free tier has a tokens-per-minute limit


# ------------------------------------------------------------------- helpers
def get_secret_key():
    """Read the API key from Streamlit secrets if it exists."""
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return None


def extract_text(uploaded_file) -> str:
    reader = PdfReader(uploaded_file)
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            pages.append("")
    return "\n".join(pages).strip()


def parse_quiz_json(raw: str):
    """Return the list of questions from the model's JSON reply."""
    raw = (raw or "").strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        start, end = raw.find("{"), raw.rfind("}")
        if start == -1 or end == -1:
            raise ValueError("The model did not return a valid quiz.")
        data = json.loads(raw[start : end + 1])
    if isinstance(data, dict):
        data = data.get("questions", [])
    if not isinstance(data, list):
        raise ValueError("The model did not return a valid quiz.")
    return data


def validate_quiz(items):
    clean = []
    for q in items:
        opts = q.get("options", [])
        ans = q.get("answer")
        if isinstance(ans, str) and ans.strip().isdigit():
            ans = int(ans.strip())
        if (
            isinstance(q.get("question"), str)
            and isinstance(opts, list)
            and len(opts) == 4
            and isinstance(ans, int)
            and 0 <= ans < 4
        ):
            clean.append(
                {
                    "question": q["question"],
                    "options": [str(o) for o in opts],
                    "answer": ans,
                    "explanation": str(q.get("explanation", "")),
                }
            )
    if not clean:
        raise ValueError("No valid questions were generated. Please try again.")
    return clean


def generate_quiz(text, num_questions, difficulty, api_key):
    client = Groq(api_key=api_key)

    system = (
        "You are an expert teacher who writes accurate multiple-choice quizzes. "
        "Base every question strictly on the provided document. "
        "Respond with ONLY a valid JSON object."
    )
    user = f"""Create {num_questions} multiple-choice questions at {difficulty} difficulty
from the document below.

Rules:
- Exactly 4 options per question, only one correct.
- Wrong options must be plausible, not silly.
- Cover different parts of the document.
- Output format (JSON object only):
{{
  "questions": [
    {{
      "question": "...",
      "options": ["...", "...", "...", "..."],
      "answer": 0,
      "explanation": "One or two sentences on why the answer is correct."
    }}
  ]
}}
"answer" is the zero-based index (0-3) of the correct option.

DOCUMENT:
\"\"\"
{text[:MAX_CHARS]}
\"\"\""""

    kwargs = dict(
        model=MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.4,
        max_tokens=8000,
        response_format={"type": "json_object"},
        extra_body={"reasoning_effort": "low"},
    )

    try:
        response = client.chat.completions.create(**kwargs)
    except BadRequestError:
        # If JSON mode is rejected, retry without it (we parse the JSON ourselves).
        kwargs.pop("response_format")
        response = client.chat.completions.create(**kwargs)

    reply = response.choices[0].message.content
    return validate_quiz(parse_quiz_json(reply))


# --------------------------------------------------------------------- state
st.session_state.setdefault("quiz", None)
st.session_state.setdefault("quiz_id", 0)
st.session_state.setdefault("submitted", False)

# ------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    secret_key = get_secret_key()
    if secret_key:
        api_key = secret_key
        st.success("API key loaded from secrets.")
    else:
        api_key = st.text_input("Groq API key", type="password")
    st.caption(f"Model: {MODEL}")
    num_questions = st.slider("Number of questions", 3, 20, 8)
    difficulty = st.select_slider("Difficulty", ["easy", "medium", "hard"], value="medium")

# ---------------------------------------------------------------------- main
st.title("📝 PDF Quiz Generator")
st.caption("Upload any PDF and get an instant multiple-choice quiz.")

pdf = st.file_uploader("Upload a PDF", type=["pdf"])

if pdf and st.button("Generate quiz", type="primary", use_container_width=True):
    if not api_key:
        st.error("Please add your Groq API key in the sidebar.")
    else:
        try:
            with st.spinner("Reading your PDF..."):
                text = extract_text(pdf)
            if len(text) < 200:
                st.error(
                    "Couldn't find enough text in this PDF. "
                    "It may be a scanned document (images only)."
                )
            else:
                if len(text) > MAX_CHARS:
                    st.info(f"Long document: only the first {MAX_CHARS:,} characters are used.")
                with st.spinner("Writing your quiz..."):
                    st.session_state.quiz = generate_quiz(
                        text, num_questions, difficulty, api_key
                    )
                st.session_state.quiz_id = int(time.time())
                st.session_state.submitted = False
        except AuthenticationError:
            st.error("Invalid Groq API key.")
        except NotFoundError:
            st.error(f"Model '{MODEL}' not found. Check console.groq.com/docs/models for the current name.")
        except RateLimitError:
            st.error("Groq rate limit reached. Wait a minute, or try fewer questions / a shorter PDF.")
        except Exception as e:
            st.error(f"Something went wrong: {e}")

# ----------------------------------------------------------------- quiz view
quiz = st.session_state.quiz
if quiz:
    st.divider()
    qid = st.session_state.quiz_id

    with st.form("quiz_form"):
        for i, q in enumerate(quiz):
            st.markdown(f"**Q{i + 1}. {q['question']}**")
            st.radio(
                "Select an answer",
                q["options"],
                index=None,
                key=f"q_{qid}_{i}",
                label_visibility="collapsed",
                disabled=st.session_state.submitted,
            )
            st.write("")
        submitted = st.form_submit_button(
            "Submit answers", disabled=st.session_state.submitted
        )
    if submitted:
        st.session_state.submitted = True
        st.rerun()

    if st.session_state.submitted:
        score = 0
        for i, q in enumerate(quiz):
            chosen = st.session_state.get(f"q_{qid}_{i}")
            if chosen == q["options"][q["answer"]]:
                score += 1
        pct = round(score / len(quiz) * 100)

        st.subheader(f"Your score: {score}/{len(quiz)} ({pct}%)")
        st.progress(score / len(quiz))

        for i, q in enumerate(quiz):
            chosen = st.session_state.get(f"q_{qid}_{i}")
            correct = q["options"][q["answer"]]
            with st.expander(f"Q{i + 1}. {q['question']}", expanded=chosen != correct):
                if chosen == correct:
                    st.success(f"Correct: {correct}")
                else:
                    st.error(f"Your answer: {chosen or 'No answer'}")
                    st.info(f"Correct answer: {correct}")
                if q["explanation"]:
                    st.write(q["explanation"])

        col1, col2 = st.columns(2)
        with col1:
            if st.button("🔁 Retake quiz", use_container_width=True):
                st.session_state.quiz_id = int(time.time())
                st.session_state.submitted = False
                st.rerun()
        with col2:
            st.download_button(
                "⬇️ Download quiz (JSON)",
                data=json.dumps(quiz, indent=2),
                file_name="quiz.json",
                mime="application/json",
                use_container_width=True,
            )
