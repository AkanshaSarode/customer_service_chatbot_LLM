# Customer Service Chatbot — Final Demo

**Target length:** about 6 minutes

## 0:00–0:45 — Introduce the project

“This is a customer-service chatbot built with Streamlit, FastAPI, Gemini, LangChain, and a FAISS-backed FAQ knowledge base. It answers course-related questions from indexed FAQs, keeps recent conversation turns for follow-ups, and uses general knowledge for unrelated questions without presenting those answers as course facts. The API also exposes health and monitoring endpoints.”

Start the app from the project directory with `python -m streamlit run src/main.py`. Open `http://127.0.0.1:8501`.

## 0:45–1:45 — Ask a customer-service question

In the chat, ask: **“What is your return policy?”**

Show the response and explain that the answer is grounded in the FAQ knowledge base. The current live response is: “As promised, we will give you a 100% refund based on the guidelines (Please refer to our course refund policy before enrolling).”

## 1:45–2:30 — Show conversation history

Ask the follow-up: **“How do I request it?”** Point out that the original question and answer remain visible above the chat input, and that the recent turns are included when building the follow-up query.

If the exact request procedure is not in the FAQs, the chatbot should say it does not know rather than invent a course policy. The conversation remains in the current browser session; reloading the page clears it.

## 2:30–3:15 — Demonstrate general knowledge

Ask: **“I want to build an AI/ML project. Which project can I build?”**

Show a few of the live suggestions, such as a spam classifier, handwritten-digit recognizer, or recommendation system. Explain that these are labeled as general suggestions, not course-specific FAQ answers.

## 3:15–4:15 — Rebuild the knowledge base

Start the API in a second terminal:

```powershell
uvicorn src.api:app --reload --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs`, run `POST /knowledge-base/rebuild`, and show the successful response: **200 OK**, `{"status":"created","documents":76}`.

## 4:15–5:15 — Show the API and monitoring

Run `GET /health` and show `{"status":"ok"}`. Run `POST /chat` with a question such as `{"question":"What is your return policy?"}` and show the answer.

Then run `GET /metrics`. Explain the total, successful, and failed request counts, the average and most recent response time in seconds, and the health status. These counters are held in memory and reset when the API process restarts.

## 5:15–6:00 — Run the tests and close

From the project directory, run:

```powershell
python -m pytest -v
```

Show **7 passed**. Close by summarizing the FAQ-grounded answers, session conversation history, live Gemini integration, API monitoring, and evaluation coverage.
