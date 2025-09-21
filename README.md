# 🧠 AI Mental Health Assistant

A FastAPI-based project for **mental health support** and **friendly conversations**.
It combines multiple modes of interaction, memory, and LLM integration.

---

## 🚀 Features

* **Multiple modes**:

  * `/anxiety` → Supportive responses for anxious moments
  * `/vent` → Silent listener with short empathy
  * `/deepanxiety` → Deeper analysis with JSON-structured emotions
  * `/deepanxietyvent` → Venting + structured insights
  * `/normal_talk` → Fun, casual friend-like chat
  * `/deep_talk` → Playful but thoughtful deep talks
* **Memory**: Powered by **FAISS vector store**, manages past chats automatically
* **Logs**: In-memory conversation logs (auto-trimmed)
* **Integrations**:

  * **Groq** (fast responses)
  * **Cerebras** (structured JSON outputs)

---

## ⚙️ Tech Stack

* **Backend**: FastAPI
* **AI/LLM**: LangChain + Groq + Cerebras
* **Vector Store**: FAISS (HuggingFace embeddings)
* **Other**: Pydantic, Requests, CORS

---

## 📌 Endpoints Overview

* `POST /anxiety` → Talk with a supportive friend
* `POST /vent` → Share your thoughts, get empathy
* `POST /deepanxiety` → Get JSON insights + reply
* `POST /deepanxietyvent` → Vent + insights
* `POST /normal_talk` → Fun conversation
* `POST /deep_talk` → Deep, reflective chat
* `POST /clear_all_data` → Clear memory + logs

---

## 🏃 Quick Start

1. Clone repo
2. Install dependencies

   ```bash
   pip install -r requirements.txt
   ```
3. Add your **API keys** in `.env`

   ```
   GROQ_API_KEY=your_key
   CEREBRAS_API_KEY=your_key
   ```
4. Run the app

   ```bash
   uvicorn main:app --reload
   ```
5. Open Swagger UI → `http://127.0.0.1:8000/docs`

---

## 📖 Notes

* Default memory size → 40 entries per FAISS store
* Conversation log keeps latest 100 messages
* Designed for experimentation, not medical advice 🚫

---

