
# Generative AI Q&A: Customer Service Chatbot for an E-learning Company

This project uses LangChain, a Google Gemini model for answers, and Hugging Face embeddings for FAQ retrieval. It provides a Streamlit Q&A system for Nullclass learners.


## Project Highlights

- Use a real CSV file of FAQs that Nullclass company is using right now. 
- Their human staff will use this file to assist their course learners.
- We will build an LLM based question and answer system that can reduce the workload of their human staff.
- Students should be able to use this system to ask questions directly and get answers within seconds



## Installation

1.Clone this repository to your local machine using:

```bash
  git clone https://github.com/aslin72/customer_service_chatbot_LLM.git
```
2.Navigate to the project directory:

```bash
  cd customer_service_chatbot_LLM
```
3. Install the required dependencies using pip:

```bash
  pip install -r requirements.txt
```
4. Add your Google AI API key to `.env` for generating chatbot answers. If you use the REST API locally, also set a separate random `API_ACCESS_TOKEN`:

```bash
  GOOGLE_API_KEY="your_api_key_here"
  API_ACCESS_TOKEN="your_long_random_token"
```
## Usage

1. Run the Streamlit app by executing:
```bash
streamlit run src/main.py

```

2.The web app will open in your browser.

- To create a knowledebase of FAQs, click on Create Knolwedge Base button. It will take some time before knowledgebase is created so please wait.
- The first knowledge-base build downloads `sentence-transformers/all-MiniLM-L6-v2` from Hugging Face and stores the FAISS index in `faiss_index_hf`.

- Once the knowledge base is created, you will see a directory called `faiss_index_hf` in the project folder.

- Now you are ready to ask questions. Type your question in Question box and hit Enter

## Retrieval evaluation

After creating the knowledge base, run the local retrieval checks from the project folder:

```bash
python -m src.evaluation
```

This evaluates exact and rephrased FAQ questions, the return-policy question, and an unsupported question. It checks retrieval only and does not call Gemini.

Retrieval uses cosine similarity from the normalized FAISS vectors, with a narrow return/refund keyword match for policy wording rather than lowering the semantic threshold.

## Gemini response evaluation

With a valid `GOOGLE_API_KEY` and an existing knowledge base, run the live Gemini response checks:

```bash
python -m src.llm_evaluation
```

The script sends one Gemini request per case and displays each answer alongside its retrieved FAQ context and expected behavior for review. Add `--rate` to score accuracy, relevance, and groundedness from 1 to 5; scores are shown as averages and are not saved.

## Conversation history

The Streamlit chat keeps the six most recent successful question-and-answer turns in the current browser session and includes them when answering follow-up questions. History is session-only and resets when the browser session is reloaded; the REST API remains stateless.

## REST API

Start the API from the project directory:

```bash
uvicorn src.api:app --reload --host 127.0.0.1 --port 8000
```

The API documentation is available at `http://127.0.0.1:8000/docs`.

- `GET /health` checks that the API is running.
- `GET /metrics` reports total, successful, and failed requests, average and last response times in seconds, and the application health status. Metrics are in-memory and reset when the API process restarts; responses with status codes below 400 count as successful.
- `POST /knowledge-base/rebuild` creates the FAISS index from `dataset/dataset.csv`.
- `POST /chat` accepts `{"question": "Do you provide any virtual internship?"}` and returns an answer.

The `/chat` and `/knowledge-base/rebuild` routes require a bearer token configured as `API_ACCESS_TOKEN` in `.env`. `/health` and `/metrics` remain public.

## Deployment

### Streamlit Community Cloud

1. Create a Community Cloud app from this repository's `main` branch and set the app file to `src/main.py`.
2. In the app's settings, add `GOOGLE_API_KEY` as a root-level secret. The app reads it from Streamlit secrets or the environment.
3. After the app starts, click **Create Knowledgebase**. Community Cloud's local app storage is temporary, so rebuild the index if the app restarts and the knowledge base is missing.

Never commit `.env` or Streamlit secrets to GitHub.

### Render API

1. In Render, create a new Blueprint from this repository. The root `render.yaml` configures the API service, installs dependencies, builds the FAQ index, starts Uvicorn, and uses `/health` as its health check.
2. Enter `GOOGLE_API_KEY` and a strong, unique `API_ACCESS_TOKEN` when Render prompts for the secret environment variables. Do not reuse your Google API key as the API token.
3. Use the service URL for API calls. `/health` and `/metrics` are public; `/chat` and `/knowledge-base/rebuild` require `Authorization: Bearer <API_ACCESS_TOKEN>`.

The API token is required for the billable chat and rebuild routes. If it is missing, those routes fail closed with HTTP 503. Render's free web services may sleep when idle and can take time to wake up.

## Sample Questions
  - Do you guys provide internship and also do you offer EMI payments?
  - Do you have javascript course?
  - Should I learn power bi or tableau?
  - I've a MAC computer. Can I use powerbi on it?
  - I don't see power pivot. how can I enable it?

## Project Structure

- main.py: The main Streamlit application script.
- embedding.py: Loads the FAQ CSV, creates the Hugging Face embeddings, and searches the FAISS index.
- llm_helper.py: Builds the Gemini-backed question-answering chain.
- langchain_helper.py: Keeps the shared helper functions used by the app and REST API.
- requirements.txt: A list of required Python packages for the project.
- .env: Configuration file for storing your Google API key.