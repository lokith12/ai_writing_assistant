# AI Writing Assistant — Week 1 Mini Project

**Skill Nexis · Generative AI & LLM Development**

A Python app that uses the **OpenAI or Google Gemini API** with different prompt
templates for four writing tasks, plus temperature control and output formatting.

## Features (matching the project brief)

| Requirement | Where it is implemented |
|---|---|
| Uses OpenAI/Gemini API | `_call_openai()` / `_call_gemini()` in `ai_writing_assistant.py` |
| Different prompt templates | `PROMPT_TEMPLATES` dict — blog, email, code, social |
| Blog writing | Task 1 |
| Email drafting | Task 2 |
| Code explanation | Task 3 |
| Social media posts | Task 4 |
| Temperature controls | `_ask_temperature()` (CLI) / slider (GUI); per-task defaults |
| Output formatting | `format_output()` + save to Markdown in `outputs/` |

Each task has its own **system prompt** (role + rules) and a **user prompt
template** with placeholders. Creative tasks (blog, social) default to a higher
temperature; precise tasks (code explanation) default to a lower one.

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Create your `.env` file:
   ```bash
   cp .env.example .env
   ```
   Then open `.env` and add your API key. Set `AI_PROVIDER` to either
   `openai` or `gemini`.

   - OpenAI key: https://platform.openai.com/api-keys
   - Gemini key (free tier available): https://aistudio.google.com/app/apikey

## Run

**Command-line version:**
```bash
python ai_writing_assistant.py
```

**Browser (GUI) version:**
```bash
streamlit run app.py
```

## How it works

1. You pick a task from the menu.
2. The app asks for the inputs that task needs (topic, tone, platform, etc.).
3. You set the temperature (or press Enter for the task default).
4. The app fills the prompt template, calls the model, and prints a formatted
   result with a word count — and can save it to `outputs/`.

## Project structure

```
ai_writing_assistant/
├── ai_writing_assistant.py   # core logic + command-line app
├── app.py                    # optional Streamlit GUI
├── requirements.txt          # dependencies
├── .env.example              # template for your API key
├── README.md                 # this file
└── outputs/                  # generated results are saved here
```

## Notes on prompt design

The quality of each result comes mostly from the **system prompt**, which sets
the model's role and output rules, and the **temperature**, which controls how
creative vs. predictable the output is. Try the same blog topic at temperature
0.2 and 0.9 to see the difference — this is a good observation to include in your
project write-up.
