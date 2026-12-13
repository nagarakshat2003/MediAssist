# MediAssist 🏥

MediAssist is an AI-powered medical triage system designed to assess patient symptoms and provide immediate triage levels, recommended actions, and department assignments. It combines a rule-based "Red Flag" safety system with an LLM-based assessment to ensure patient safety and efficient care routing.

## 🚀 Features

- **AI-Driven Triage**: Uses a Large Language Model (Ollama, Gemini or Claude) to analyze symptoms, medical history, and patient demographics.
- **Safety First (Red Flag System)**: A deterministic rule-based engine that overrides AI assessments when critical "red flag" symptoms (e.g., cardiac event or stroke indicators) are detected.
- **Automated Routing**: Matches patients to the appropriate medical department based on their triage level.
- **Structured Reporting**: Generates detailed triage reports including confidence scores, reasoning, and estimated wait times.
- **FastAPI Backend**: High-performance REST API for seamless integration with frontend applications.
- **Local Storage**: Integrated SQLite database for persisting triage reports and patient data.

## 🛠️ Tech Stack

- **Framework**: FastAPI
- **Language**: Python 3.x
- **Database**: SQLAlchemy / SQLite
- **AI Engine**: Ollama, Google Gemini or Anthropic Claude
- **Server**: Uvicorn

## 📋 API Endpoints

Every endpoint except `/` requires the `X-API-Key` header to match `API_KEY`.

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/triage` | `POST` | Submit patient symptoms and receive a triage report. |
| `/report/{patient_id}` | `GET` | Retrieve a full triage report for a specific patient. |
| `/escalate/{patient_id}` | `POST` | Manually escalate a patient's triage level to EMERGENCY. |
| `/discharge/{patient_id}` | `POST` | Release the patient's department slot. |
| `/` | `GET` | Health check / Root endpoint. |

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.10+
- One LLM provider: [Ollama](https://ollama.ai/) running locally, a Gemini API key, or an Anthropic API key.

### Installation
1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd MediAssist
   ```

2. **Create and activate a virtual environment**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Environment Configuration**:
   Copy the environment template, then set `API_KEY`, `LLM_PROVIDER` (`ollama`, `gemini` or `anthropic`) and that provider's settings:
   ```bash
   cp .env.example .env
   ```

## 🏃 Running the Application

Start the server using Uvicorn:
```bash
uvicorn main:app --reload
```
The API will be available at `http://localhost:8000`. You can access the interactive API documentation (Swagger UI) at `http://localhost:8000/docs`.

## 📂 Project Structure

```text
MediAssist/
├── app/
│   ├── controllers/    # Request handling and orchestration
│   ├── models/         # Data schemas and database models
│   ├── services/       # Business logic (Triage, LLM, Red Flag, Department, Logging)
│   ├── db.py           # Database initialization and session management
│   ├── storage.py      # Data persistence layer
│   └── routes.py       # API endpoint definitions
├── logs/               # Application logs (created at runtime)
├── main.py             # Application entry point
├── requirements.txt    # Project dependencies
└── tests/              # Test suite for triage logic
```

## 🛡️ Triage Logic Flow

1. **Symptom Submission**: Patient submits age, gender, symptoms, and medical history.
2. **Red Flag Check**: The system first checks for critical patterns (e.g., Chest Pain + Shortness of Breath). If found, it immediately assigns `EMERGENCY` status.
3. **LLM Assessment**: If no red flags are found, the symptoms are sent to the LLM for a nuanced assessment. If the model is down or misconfigured, `POST /triage` returns `503 Service Unavailable` (`504 Gateway Timeout` if it did not respond in time), with a `Retry-After` header. No report is stored and no department slot is taken.
4. **Department Matching**: Based on the triage level (`EMERGENCY`, `URGENT`, `STANDARD`, `SELF_CARE`), the system assigns the patient to the most appropriate department.
5. **Report Generation**: A final report is generated with a recommended action and estimated wait time.

