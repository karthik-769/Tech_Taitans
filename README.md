# Banking Customer Support Copilot

**Hackathon problem ID:** PS-04 — GenAI Customer-Support Copilot for Banking (BFSI)

## Team members

| Roll number | Name |
|---|---|
| 24ATA05036 | Zaiba Kousar |
| 24ATA05004 | Afra Ulfath |
| 24ATA05007 | Srinath Reddy |
| 24ATA05008 | A Jeevan |
| 24ATA05196 | Karthik Reddy M |
| 24ATA05250 | Pallala Thirumaleshwar Reddy |
| 24ATA05023 | B. Tejeswar Reddy |
| 24ATA05240 | N Harthik Raj |

## College 
G Pullaiah College of Engineering and Technology 

## Solution overview

This project is a local Streamlit copilot that helps answer common SBI banking-support questions. It classifies a customer's intent across the 77 Banking77 categories, searches approved SBI documents, and provides evidence-based answers with document and page citations. Safety checks handle investment advice, out-of-scope requests, prompt injection, credentials, and requests for another person's private information. Customers can prepare a masked conversation summary for a human agent. The app also includes a 30-question evaluation view and an analytics dashboard based on local conversation logs.

The demo runs with a small local Ollama model and CPU-based retrieval. It does not access customer accounts or connect to live SBI systems. Telugu responses are available as an optional feature and need review by a fluent speaker.

## Architecture

```mermaid
flowchart TD
    Customer[Customer question] --> UI[Streamlit chat]
    UI --> Mask[PII masking]
    Mask --> Safety{Safety checks}
    Safety -->|Refused| Refusal[Safe refusal]
    Safety -->|Allowed| Intent[Banking77 intent classifier<br/>Sentence Transformers + scikit-learn]
    Intent --> Retrieve[Search approved SBI passages]

    subgraph Indexing[Document indexing]
        PDFs[Approved SBI PDFs and support guide] --> Extract[pypdf text and page extraction]
        Extract --> Embed[Sentence Transformer embeddings]
        Embed --> Chroma[ChromaDB index]
        Embed -. fallback .-> TFIDF[TF-IDF retrieval]
    end

    Chroma --> Retrieve
    TFIDF --> Retrieve
    Retrieve --> Filter[Filter unsafe or instruction-like passages]
    Filter --> Evidence[Retrieved passages with source and page]
    Evidence --> LLM[Ollama Qwen2.5 3B]
    LLM --> Validate[Citation, number, and evidence checks]
    Validate -->|Pass| Answer[Cited answer]
    Validate -->|Fail| Fallback[Extractive cited fallback or unable-to-answer response]
    Refusal --> Output[Response in chat]
    Answer --> Translate{Telugu selected?}
    Fallback --> Translate
    Translate --> Output

    UI -->|Masked query and result metadata| Logs[Local JSONL logs]
    Logs --> Analytics[Analytics tab]
    UI -->|Prepare handoff| Handoff[Masked conversation summary for human agent]
```

Intent confidence is displayed for context and does not block retrieval. Safety checks can stop a request before retrieval; if document evidence or answer checks are insufficient, the app falls back instead of relying on an unsupported generated answer.

## Screenshots

These screenshots were captured on December 9, 2026. Evaluation and analytics values reflect the local data and code at the time of capture; rerun evaluation before quoting the numbers.

### Customer chat and safety behavior

![Customer chat showing an out-of-scope refusal and an earlier HDFC test response](docs/screenshots/older-safety-demo.png)

The HDFC response shown here is an earlier prototype behavior. A source-bank guard was added afterward; the project only has approved SBI sources.

### Evaluation

![Evaluation tab showing the 30-question screening metrics](docs/screenshots/evaluation.png)

The displayed values are retrieval and citation heuristics, not a measured hallucination rate or proof of factual correctness.

### Approved source passages

![Approved sources tab listing indexed document passages with citations](docs/screenshots/approved-sources.png)

### Analytics dashboard

![Analytics dashboard with query totals, intent counts, and date and intent filters](docs/screenshots/analytics.png)

### Earlier low-confidence flow

![Earlier customer chat capture that asked for clarification below a 50 percent intent threshold](docs/screenshots/older-low-confidence-flow.png)

This is an earlier capture: the live intent-confidence cutoff was later removed, so current chat continues to document retrieval even when intent confidence is low.


## First-time setup (Windows PowerShell)

Run these steps once from the project folder. Keep the PDF files under `data/documents/` so the app can index them.

1. Open PowerShell and enter the project directory:

   ```powershell
   cd "C:\Users\karth\OneDrive\Desktop\projects\chatbot"
   ```

2. Create the virtual environment and install the project dependencies. You do not need to activate the environment; using its Python directly also avoids PowerShell activation-policy issues.

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

3. Install [Ollama](https://ollama.com) if needed and download the model once:

   ```powershell
   ollama pull qwen2.5:3b
   ```

4. Train the Banking77 intent classifier once. The first run downloads the public dataset and sentence-transformer encoder; it writes the model and held-out metrics under `artifacts/`.

   ```powershell
   .\.venv\Scripts\python.exe .\scripts\train_intent.py
   ```

   The recorded test accuracy and per-class report are written to `artifacts/intent_metrics.json`. If you reclone the project or remove `artifacts/`, train it again.

5. Start the app once using the repeatable startup steps below. The app builds the document index from `data/documents/` on startup. If you add or replace a source later, click **Rebuild document index** in the app sidebar.

## Start the app every time

The app needs Ollama and Streamlit. On many Windows installations, Ollama starts automatically in the background when you sign in. If it is already running, skip the Ollama terminal step.

1. Open PowerShell window 1, go to the project folder, and start Ollama only if it is not already running:

   ```powershell
   cd "C:\Users\karth\OneDrive\Desktop\projects\chatbot"
   ollama serve
   ```

   Leave this window open. If the terminal says the port is already in use, Ollama is already running; continue to the next step.

2. Open PowerShell window 2, go to the project folder, and launch Streamlit:

   ```powershell
   cd "C:\Users\karth\OneDrive\Desktop\projects\chatbot"
   .\.venv\Scripts\python.exe -m streamlit run .\app.py
   ```

   Leave this window open while presenting. Streamlit prints a **Local URL**, usually `http://localhost:8501`; open it in your browser. To stop the app, press **Ctrl+C** in this window. Close the Ollama window only if you started Ollama manually and are finished.

3. In the app, choose **Rebuild document index** after adding/changing documents. Choose the response language in the sidebar as needed.

### Quick startup checklist

- Confirm the project folder is `C:\Users\karth\OneDrive\Desktop\projects\chatbot`.
- Confirm Ollama is running and the model is installed: `ollama list` should show `qwen2.5:3b`.
- Start Streamlit with the command above and open the Local URL it prints.
- Keep both services running during the demo. The first model response may take longer while the model loads.

### Troubleshooting startup

- **`ollama` is not recognized:** install Ollama, then close and reopen PowerShell so it refreshes PATH.
- **Ollama port already in use:** do not start a second server; the existing Ollama service is likely running.
- **Model not found:** run `ollama pull qwen2.5:3b` once, then retry the chat.
- **`No module named streamlit` or another dependency:** run `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` from the project folder.
- **Intent model not trained:** run `.\.venv\Scripts\python.exe .\scripts\train_intent.py` from the project folder.
- **A new PDF is not reflected:** place it in `data/documents/`, click **Rebuild document index**, and retry.
- **Wrong folder or “file not found”:** run `pwd` and confirm the path ends with `\projects\chatbot`.

Without a responding Ollama model, the app uses a cited extractive fallback when the documents contain relevant evidence.

## Add approved bank documents

Place approved text-based PDFs, Markdown, or text files under `data/documents/`, then use **Rebuild document index** in the app sidebar. PDF citations include page numbers. Scanned image-only PDFs need OCR before they can be searched. Do not add documents you are not authorized to use. The SBI knowledge file records official source URLs and a review date; check the source again before relying on changing rates, fees, or timelines.

## Prototype behavior

- Banking77 train/test evaluation uses sentence-transformer embeddings and scikit-learn logistic regression. Run the training script to create the classifier artifact.
- Customer chat displays the top Banking77 intent and confidence as context. Confidence does not block retrieval; document relevance, safety checks, and grounded-answer checks determine the response or fallback.
- Retrieval uses sentence-transformers and ChromaDB when installed and working; it falls back to local TF-IDF if embedding setup fails.
- The local LLM is asked to answer only from retrieved passages and include citations. Low relevance produces an unresolved response and offers agent handoff.
- Investment-advice and configured out-of-scope prompts are refused before answer generation.
- Questions that name another bank are refused before retrieval unless approved sources for that bank are added; SBI product passages are not used to answer another bank's policy questions.
- The chat refuses requests for another person's private banking data, authentication credentials, hidden prompts, and instruction overrides. Suspicious retrieved passages are excluded, and generated claims must pass citation, number, and evidence-word checks or the app uses an extractive cited fallback. These checks reduce unsupported answers but do not prove semantic correctness.
- Conversation logs are local JSONL under `data/logs/`; emails, validated Indian mobile/Aadhaar/card/PAN/IFSC formats, contextual account and customer IDs, UPI IDs, and labeled PIN/OTP/password values are masked before writing. Ordinary amounts and unrelated numeric references are retained. This is a demo safeguard, not a complete data-loss prevention system.
- Chat messages and handoff summaries use per-Streamlit-session state; the app does not load another session's conversation into a customer's chat.
- Handoff summaries use recent masked conversation text and remind the agent to follow secure identity verification.
- The sidebar response-language selector can request a Telugu translation from the local model. Obvious mixed-script output, changed citations, or changed numbers fall back to the English answer; fluent-speaker review is still required before a live demo.
- The 30-question check reports evidence-term and citation heuristics. Review the answers and citations manually; those heuristics do not prove semantic groundedness or a true hallucination rate.
- The Analytics tab reads actual local conversation logs, filters by date and intent, shows intent/retrieval/escalation trends, and exports aggregate-only CSV. Older log entries without session or retrieval metadata are identified as incomplete in the dashboard.

## Manual phase checkpoints

1. Review the source-linked SBI knowledge file and confirm it covers the product questions for the demo.
2. Run the Banking77 training command, inspect misclassified examples, and record the held-out accuracy.
3. Review the indexed source passages and a sample of cited answers; run the 30-question document check.
4. Try advice, out-of-scope, and personal-data examples; inspect masked logs and the agent summary.
5. Run the app on the presentation machine and verify latency, citations, refusal, and handoff.
6. For the optional Telugu feature, review output with a fluent speaker before the demo.
