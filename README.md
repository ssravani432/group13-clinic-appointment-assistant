# group13-clinic-appointment-assistant
# Clinic Appointment Assistant

A task-oriented assistant for clinic information and appointment requests. Its
A RAG pipeline indexes text-based PDFs and a curated FAQ JSON file into Chroma.
The FAQ skill matches the user question, then uses a local Ollama LLM to produce
a readable grounded response. The included directory
and schedule are for demonstration; the application does not contact a clinic
or provide medical advice.

## Features and scope

- Start from welcome buttons for appointment booking or clinic information.
- Search listed providers by specialization.
- Collect a patient's name, specialization, date, and time over multiple turns.
- Choose the appointment date from a calendar picker.
- Choose specialties and date-specific available times using conversation
  buttons.
- Validate dates and appointment times, offer available alternatives, and
  accept corrections before confirmation.
- Confirm, cancel, and simulate booking an appointment.
- Ask a clinic-information question and return the closest matching answer
  from the curated FAQ JSON.
- Keep each chat's dialogue state in Streamlit session memory; persist example
  doctors and appointments in SQLite and the local vector index in Chroma.

## Architecture

```text
Streamlit UI (src/main.py compatibility entrypoint)
       |
       +--> guardrails --> medical_appointment_skill
       |                         | dialogue manager + intent extraction
       |                         +--> SQLite (demo appointment schedule)
       |
       +--> medical_faq_skill --> services/ragservice.py
                                  1. PDF pages + FAQ JSON
                                  2. text extraction and overlapping chunks
                                  3. Chroma embeddings (all-MiniLM-L6-v2 ONNX)
                                  4. persistent Chroma vectors + citations
                                  5. top-k retrieval
                                  6. matched FAQ passed to the FAQ skill
                                     for local Ollama response generation
```

| Component | Responsibility | Design choice |
|---|---|---|
| `src/module_1_ui_safety/main.py` | Welcome choices, Streamlit UI, guardrail checks, and skill routing | Local demonstration interface |
| `src/module_1_ui_safety/guardrails.py` | Input size checks and medical-advice boundary | Keeps the assistant within informational/simulation scope |
| `src/module_2_appointment/medical_appointment_skill.py` | Doctor lookup and appointment conversation | Deterministic state machine; no LLM decides slot outcomes |
| `src/module_2_appointment/dialogue_manager.py`, `nlp.py` | Booking state and rule-based intent/entity extraction | Inspectable for the narrow scheduling workflow |
| `src/module_2_appointment/database.py` | Example provider directory and unique appointment slots | SQLite for a repeatable demonstration |
| `src/module_3_knowledge_rag/medical_faq_skill.py` | FAQ matching and optional response generation | Gets the best FAQ from RAG, caches answers, and optionally calls Ollama |
| `src/module_3_knowledge_rag/ragservice.py` | PDF/JSON ingestion, chunking, embedding, and retrieval | Retrieval-only service; the FAQ skill owns prompt and LLM logic |
| `src/module_3_knowledge_rag/knowledgebase/medical_faq.json` | Curated demonstration clinic information | Small editable FAQ corpus |

### RAG and model configuration

The service extracts text page-by-page from PDFs under `data/knowledge/` and
loads question/answer records from
`src/module_3_knowledge_rag/knowledgebase/medical_faq.json`.
Documents are split into 180-word chunks with 30 words of overlap by default.
Chroma's `DefaultEmbeddingFunction` uses the local `all-MiniLM-L6-v2` ONNX
embedding model; vectors and metadata are persisted under `data/chroma/`.
Each PDF chunk retains its relative filename and page number; FAQ chunks cite
their JSON filename and FAQ number. Clinic-information chat searches only FAQ
records using Chroma cosine distance and returns the best-matching stored
answer, with a `0.75` maximum distance threshold. Unmatched questions receive
a prompt to ask about supported clinic topics rather than the whole FAQ corpus.

The clinic-information skill retrieves the closest FAQ record and returns that
curated answer directly by default. This avoids Ollama latency and prevents
unsupported rewrites. Chroma's embedding model is downloaded on first use, so
initial indexing needs internet access. Set `ENABLE_FAQ_LLM=true` to optionally
rewrite accepted FAQ matches through Ollama. Ollama uses the local HTTP API
(default model `llama3.2:1b`) and requires an `OLLAMA_BASE_URL` reachable from
the app environment.

The appointment workflow remains deterministic and does not use RAG/LLM output to
choose doctors, validate slots, or create bookings. SQLite's unique constraint
prevents duplicate bookings for the same doctor, date, and time.

## Setup and run

Use Python 3.10 or later.

Terminal 1:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
ollama pull llama3.2:3b
ollama serve
```

Terminal 2, from the project directory:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run src/main.py
```

Configuration can be changed in `.env`: `PDF_DIR`, `CHROMA_PATH`,
`FAQ_JSON`, `OLLAMA_BASE_URL`, and `OLLAMA_MODEL`. Add authorized, current
clinic reference PDFs to `data/knowledge/`. The included guide and FAQ provide
example content for this assignment; replace them with approved clinic
materials before representing the system as an official service.
Scanned/image-only PDFs require OCR before ingestion; this phase supports
text-based PDFs.

The local embedding model is downloaded on first use (internet access is
required once). The LLM runs locally through Ollama; no hosted API key is used.
The Chroma and SQLite data directories are local runtime state and are ignored
by Git.

## Test

Tests use temporary SQLite/vector-independent fixtures and do not require a
running Ollama server:

```powershell
python -m unittest discover -s tests -v
```

## Phase I scenario checklist

| Scenario | Example input | Expected behavior / success criterion |
|---|---|---|
| Doctor lookup | “Show me Cardiology doctors” | Returns only matching listed providers |
| Clinic FAQ | “What time does the clinic open?” | Retrieved answer includes PDF filename/page citation |
| Multi-turn booking | Select “Book an appointment” then answer prompts | Retains collected values, shows date-specific availability, and confirms the selected slot |
| User correction | “Actually, 11:00 AM” at confirmation | Rechecks availability and shows corrected summary |
| Slot conflict | Request a booked slot | Does not book it; shows alternatives and retains other details |
| Invalid date/time | Past/impossible date or unsupported time | Explains issue and asks for a replacement |
| Cancellation | “Cancel this” during booking | Clears pending booking state without creating an appointment |

## Evaluation approach

Use at least these measures when running the scenario set:

- **Task completion rate:** successful booking/search scenarios divided by
  attempted valid scenarios.
- **Slot correctness:** every confirmed appointment must be in the requested
  specialization and an available slot; duplicate slots must never be booked.
- **Context retention:** count correctly retained booking fields across turns.
- **RAG citation coverage:** answerable questions whose responses cite the
  correct PDF page or FAQ record divided by answerable questions.
- **Unsupported-answer rate:** questions with no matching source for which the
  assistant nevertheless provides clinic facts. Target zero in the test set.
- **Latency:** measure retrieval and full local-LLM response separately over a
  documented workload; repeat runs and report the model/hardware.

Record actual outputs, screenshots, environment/library versions, hardware,
and measurements during the required Prayogshala demonstration. Unit tests
are functional evidence, not a substitute for the assignment's screenshots,
video, or measured evaluation table.

## Limitations and Phase II opportunities

- Rule-based NLP supports a deliberately small set of booking phrasings.
- Booking state is held in Streamlit session memory and is not restored after a
  browser session ends.
- PDF ingestion handles embedded text, not scanned-page OCR or complex tables.
- Retrieval has no reranker; the initial relevance-distance threshold needs
  evaluation before using a different corpus.
- Ollama quality and speed depend on the locally selected model and hardware.
- Appointment requests are stored in the local demo schedule; no real clinic
  integration is configured.

## Repository structure

```text
src/
  main.py
  module_1_ui_safety/
    main.py
    guardrails.py
  module_2_appointment/
    database.py
    dialogue_manager.py
    nlp.py
    medical_appointment_skill.py
  module_3_knowledge_rag/
    ragservice.py
    medical_faq_skill.py
    knowledgebase/medical_faq.json
data/knowledge/                 # included guide and approved clinic PDFs
tests/
  module_4_testing_deployment/test_app.py
docs/DEVELOPER_GUIDE.md
.github/workflows/ci.yml
Dockerfile
pyproject.toml
requirements.txt
agentcard.json
```

See [docs/DEVELOPER_GUIDE.md](docs/DEVELOPER_GUIDE.md) for extending the corpus,
configuration, Docker notes, and implementation details.

Potential Phase II work: expand/evaluate intent extraction, add persistent
conversation sessions, OCR/table-aware ingestion, retrieval evaluation and
reranking, and a real clinic integration only with explicit authorization.

## Contribution and submission evidence

Fill this table with the actual team members, commits, and video timestamps.
Do not claim work or invent names/registration numbers. The assignment requires
four members to explain and execute their own modules.

| Member | BITS ID | Owned module | Module link | Video time |
|---|---|---|---|---|
| Triveni G | 2025AA05908 | Module 1 - UI Safety | [View module](https://github.com/ssravani432/group13-clinic-appointment-assistant/tree/main/src/module_1_ui_safety) | 5 min |
| SP Keerthana | 2025AA05943 | Module 2 - Appointment | [View module](https://github.com/ssravani432/group13-clinic-appointment-assistant/tree/main/src/module_2_appointment) | 2 min |
| Sravani S | 2025AA05869 | Module 3 - RAG implementation | [View module](https://github.com/ssravani432/group13-clinic-appointment-assistant/tree/main/src/module_3_knowledge_rag) | 3 min |
| Hazari Naveen Kumar | 2025AA05847 | Module 4 - Testing and project setup | [View module](https://github.com/ssravani432/group13-clinic-appointment-assistant/tree/main/tests) | 7 min |

Disclose meaningful AI assistance in the final report and verify every result
and code path as a group. Keep private data and credentials out of the repo.

## AI assistance disclosure

Generative AI tools (ChatGPT) were used as supporting tools during the project development and documentation process.

AI assistance was used for:
  Understanding software architecture and modular design.
  Reviewing and explaining Python code and test cases.
  Adding descriptive comments to existing test cases without modifying the implementation.
  Understanding RAG concepts, PDF processing, embeddings, and Docker configuration.

All AI-assisted suggestions were reviewed by the team. The team remains responsible for the implementation, validation, testing, and final submission.
