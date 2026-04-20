from flask import Flask, render_template, request, jsonify
import os
import json
import requests
from dotenv import load_dotenv

load_dotenv()  # Loads .env for local dev; on Render uses env vars directly

app = Flask(__name__)

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/what-is-rag")
def what_is_rag():
    return render_template("what_is_rag.html")

@app.route("/data-ingestion")
def data_ingestion():
    return render_template("data_ingestion.html")

@app.route("/chunking")
def chunking():
    return render_template("chunking.html")

@app.route("/embeddings")
def embeddings():
    return render_template("embeddings.html")

@app.route("/vector-databases")
def vector_databases():
    return render_template("vector_databases.html")

@app.route("/similarity-search")
def similarity_search():
    return render_template("similarity_search.html")

@app.route("/pipeline")
def pipeline():
    return render_template("pipeline.html")

@app.route("/prompting")
def prompting():
    return render_template("prompting.html")

@app.route("/quiz")
def quiz():
    return render_template("quiz.html")

@app.route("/api/personalized-message", methods=["POST"])
def personalized_message():
    data = request.get_json()
    score = data.get("score", 0)
    total = data.get("total", 5)
    topic = data.get("topic", "RAG")
    wrong_questions = data.get("wrong_questions", [])
    pct = round((score / total) * 100) if total > 0 else 0

    wrong_text = ""
    if wrong_questions:
        wrong_text = "The learner got these questions wrong:\n" + "\n".join(
            f"- Q: {q['question']} | Correct answer: {q['correct_answer']}"
            for q in wrong_questions[:5]
        )

    system_prompt = """You are a warm, encouraging learning coach. Write a short personalized feedback message (3-4 sentences) for a learner who just completed a RAG quiz. Be specific about what to review based on their wrong answers. Be encouraging but honest. Write in flowing conversational sentences. Do not use bullet points or start with generic openers like Great job."""

    user_prompt = f"""Learner scored {score}/{total} ({pct}%) on topic: {topic}.
{wrong_text}
Write a personalized 3-4 sentence message telling them what to focus on and one concrete action to improve."""

    if not GROQ_API_KEY:
        if pct == 100:
            return jsonify({"message": f"Outstanding! You've mastered {topic} with a perfect score. You clearly understand the concepts deeply — try increasing the difficulty or exploring advanced RAG patterns like RAG-Fusion next."})
        elif pct >= 60:
            return jsonify({"message": f"Good work on {topic}! You have a solid foundation but a few concepts need attention. Review the questions you got wrong, re-read those module sections, then retake the quiz."})
        else:
            return jsonify({"message": f"You're building your understanding of {topic} — keep going! The questions you missed suggest revisiting the core concepts. Try the interactive demos in the module before retaking."})

    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
    payload = {
        "model": "llama-3.3-70b-versatile",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": 0.8,
        "max_tokens": 200
    }
    try:
        resp = requests.post(GROQ_API_URL, headers=headers, json=payload, timeout=20)
        resp.raise_for_status()
        message = resp.json()["choices"][0]["message"]["content"].strip()
        return jsonify({"message": message})
    except Exception as e:
        return jsonify({"message": f"You scored {pct}% on {topic}. Review the concepts you found tricky and retake the quiz to strengthen your understanding!"})


@app.route("/api/generate-quiz", methods=["POST"])
def generate_quiz():
    data = request.get_json()
    topic = data.get("topic", "RAG (Retrieval Augmented Generation)")
    num_questions = data.get("num_questions", 5)

    system_prompt = """You are an expert educator creating quiz questions about RAG (Retrieval Augmented Generation).
Generate exactly the requested number of multiple choice questions.
Respond ONLY with valid JSON, no markdown, no explanation.
Format:
{
  "questions": [
    {
      "question": "Question text here?",
      "options": ["A) Option 1", "B) Option 2", "C) Option 3", "D) Option 4"],
      "correct": 0,
      "explanation": "Brief explanation of why this is correct."
    }
  ]
}
correct is the 0-based index of the correct option."""

    user_prompt = f"Generate {num_questions} quiz questions about: {topic}. Make them beginner-friendly but insightful."

    if not GROQ_API_KEY:
        # Fallback sample questions
        return jsonify({
            "questions": [
                {
                    "question": "What does RAG stand for?",
                    "options": ["A) Retrieval Augmented Generation", "B) Random Access Generation", "C) Recursive Automated Generation", "D) Ranked Augmented Graphs"],
                    "correct": 0,
                    "explanation": "RAG stands for Retrieval Augmented Generation — a technique that combines information retrieval with language model generation."
                },
                {
                    "question": "Why do we split documents into chunks before storing in a vector database?",
                    "options": ["A) To save storage space", "B) Because LLMs have context window limits and smaller chunks improve retrieval precision", "C) Because vector databases only support small files", "D) To reduce API costs"],
                    "correct": 1,
                    "explanation": "Chunking is necessary because LLMs have limited context windows and smaller, focused chunks lead to more precise retrieval results."
                },
                {
                    "question": "What is a vector embedding?",
                    "options": ["A) A compressed image file", "B) A database index", "C) A numerical representation of text that captures semantic meaning", "D) A type of neural network layer"],
                    "correct": 2,
                    "explanation": "Vector embeddings are dense numerical representations of text where semantically similar text has vectors that are close together in vector space."
                },
                {
                    "question": "Which metric is most commonly used for similarity search in RAG systems?",
                    "options": ["A) Euclidean distance only", "B) Cosine similarity", "C) Manhattan distance", "D) Hamming distance"],
                    "correct": 1,
                    "explanation": "Cosine similarity measures the angle between two vectors, making it robust to vector magnitude differences — ideal for semantic search."
                },
                {
                    "question": "What problem does RAG primarily solve?",
                    "options": ["A) Slow inference speed", "B) LLM hallucinations and outdated knowledge cutoffs", "C) High training costs", "D) Lack of GPU resources"],
                    "correct": 1,
                    "explanation": "RAG addresses LLM hallucinations by grounding responses in retrieved documents, and solves the knowledge cutoff problem by querying up-to-date external knowledge."
                }
            ]
        })

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "llama-3.3-70b-versatile",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": 0.7,
        "max_tokens": 2000
    }

    try:
        resp = requests.post(GROQ_API_URL, headers=headers, json=payload, timeout=30)
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        # Strip any accidental markdown
        content = content.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
        parsed = json.loads(content)
        return jsonify(parsed)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)