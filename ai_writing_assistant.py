"""
AI Writing Assistant  -  Skill Nexis | LLM Development | Week 1 Mini Project
===========================================================================

A command-line Python app that generates text for four different tasks using
the OpenAI or Google Gemini API:

    1. Blog writing
    2. Email drafting
    3. Code explanation
    4. Social media posts

Features
--------
* Different, task-specific prompt templates (system + user prompts)
* Temperature control  (creativity slider, 0.0 - 1.0)
* Output formatting      (clean display, word count, save to file)
* Works with OpenAI *or* Gemini  (set AI_PROVIDER in your .env)

Setup
-----
1.  pip install -r requirements.txt
2.  Copy .env.example to .env and add your API key.
3.  python ai_writing_assistant.py
"""

import os
import datetime
import textwrap

from dotenv import load_dotenv

load_dotenv()  # read API keys / settings from a local .env file

# ---------------------------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------------------------

# Which provider to use: "openai" or "gemini".  Set in .env, defaults to openai.
PROVIDER = os.getenv("AI_PROVIDER", "openai").lower()

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


# ---------------------------------------------------------------------------
# 2. PROMPT TEMPLATES
# ---------------------------------------------------------------------------
# Each task has:
#   - a "system" prompt that sets the model's role and rules
#   - a "user" template with {placeholders} we fill in from user input
#   - a sensible default temperature (creative tasks are higher)

PROMPT_TEMPLATES = {
    "blog": {
        "name": "Blog post",
        "system": (
            "You are an expert blog writer. You write clear, engaging, well-"
            "structured articles with a strong hook, logical sections with "
            "subheadings, and a short conclusion. You avoid filler and keep the "
            "tone friendly but informative."
        ),
        "user": (
            "Write a blog post on the topic: \"{topic}\".\n"
            "Target length: about {length} words.\n"
            "Tone: {tone}.\n"
            "Use Markdown with a title (#), subheadings (##), and short paragraphs."
        ),
        "default_temperature": 0.8,
        "inputs": [
            ("topic", "Blog topic", None),
            ("length", "Approx word count", "500"),
            ("tone", "Tone (e.g. casual, professional, witty)", "friendly"),
        ],
    },

    "email": {
        "name": "Email draft",
        "system": (
            "You are a professional communication assistant. You write clear, "
            "polite, and appropriately concise emails. You include a subject "
            "line, a suitable greeting, a focused body, and a sign-off."
        ),
        "user": (
            "Write an email with the following details.\n"
            "Purpose / what to say: {purpose}\n"
            "Recipient: {recipient}\n"
            "Tone: {tone}.\n"
            "Format the output as:\nSubject: ...\n\n<email body>"
        ),
        "default_temperature": 0.6,
        "inputs": [
            ("purpose", "What is the email about", None),
            ("recipient", "Who is it to (e.g. my manager, a client)", "the recipient"),
            ("tone", "Tone (e.g. formal, friendly, apologetic)", "professional"),
        ],
    },

    "code": {
        "name": "Code explanation",
        "system": (
            "You are a patient senior software engineer and teacher. You explain "
            "code clearly for a learner: first a one-line summary of what it does, "
            "then a step-by-step walk-through, and finally any bugs, risks, or "
            "possible improvements. You are accurate and never invent behaviour "
            "that the code does not have."
        ),
        "user": (
            "Explain the following {language} code.\n"
            "Explanation detail level: {level}.\n\n"
            "```{language}\n{code}\n```"
        ),
        "default_temperature": 0.3,   # low: we want accuracy, not creativity
        "inputs": [
            ("code", "Paste the code (end with a single '.' on its own line)", None),
            ("language", "Programming language", "python"),
            ("level", "Detail level (brief / detailed)", "detailed"),
        ],
    },

    "social": {
        "name": "Social media post",
        "system": (
            "You are a social media copywriter. You write short, punchy, "
            "scroll-stopping posts tailored to each platform's style and length. "
            "You use an appropriate number of relevant hashtags and, where it "
            "fits, a clear call to action."
        ),
        "user": (
            "Write a social media post.\n"
            "Platform: {platform}\n"
            "Topic / message: {topic}\n"
            "Tone: {tone}.\n"
            "Keep it suitable for the platform's typical length and include "
            "relevant hashtags."
        ),
        "default_temperature": 0.9,   # high: creativity helps here
        "inputs": [
            ("topic", "What is the post about", None),
            ("platform", "Platform (LinkedIn / X / Instagram / etc.)", "LinkedIn"),
            ("tone", "Tone (e.g. excited, professional, playful)", "engaging"),
        ],
    },
}


# ---------------------------------------------------------------------------
# 3. MODEL CALLS  (OpenAI and Gemini)
# ---------------------------------------------------------------------------

def _call_openai(system_prompt, user_prompt, temperature):
    """Call the OpenAI Chat Completions API."""
    from openai import OpenAI

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set. Add it to your .env file.")

    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        temperature=temperature,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return response.choices[0].message.content.strip()


def _call_gemini(system_prompt, user_prompt, temperature):
    """Call the Google Gemini API."""
    import google.generativeai as genai

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set. Add it to your .env file.")

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(
        model_name=GEMINI_MODEL,
        system_instruction=system_prompt,
    )
    response = model.generate_content(
        user_prompt,
        generation_config={"temperature": temperature},
    )
    return response.text.strip()


def generate(task_key, values, temperature=None):
    """
    Build the prompt for a task and call the selected provider.

    task_key    : one of 'blog', 'email', 'code', 'social'
    values      : dict of the {placeholders} the template needs
    temperature : override the task's default temperature (optional)
    """
    template = PROMPT_TEMPLATES[task_key]
    system_prompt = template["system"]
    user_prompt = template["user"].format(**values)

    if temperature is None:
        temperature = template["default_temperature"]

    if PROVIDER == "gemini":
        return _call_gemini(system_prompt, user_prompt, temperature)
    return _call_openai(system_prompt, user_prompt, temperature)


# ---------------------------------------------------------------------------
# 4. OUTPUT FORMATTING
# ---------------------------------------------------------------------------

def format_output(task_name, text, temperature):
    """Return a nicely framed version of the model's output for the console."""
    line = "=" * 70
    word_count = len(text.split())
    header = (
        f"{line}\n"
        f"  {task_name.upper()}   |   temperature={temperature}   |   "
        f"{word_count} words\n"
        f"{line}\n"
    )
    # Wrap plain paragraphs to 70 cols but leave code/markdown lines intact.
    wrapped_lines = []
    for raw_line in text.split("\n"):
        if raw_line.strip().startswith(("#", "-", "*", "```", "Subject:")) or len(raw_line) <= 70:
            wrapped_lines.append(raw_line)
        else:
            wrapped_lines.append("\n".join(textwrap.wrap(raw_line, width=70)))
    body = "\n".join(wrapped_lines)
    return f"{header}\n{body}\n\n{line}\n"


def save_output(task_name, text):
    """Save the output to a timestamped Markdown file in ./outputs."""
    os.makedirs("outputs", exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = task_name.lower().replace(" ", "_")
    path = os.path.join("outputs", f"{safe_name}_{stamp}.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# {task_name}\n\n{text}\n")
    return path


# ---------------------------------------------------------------------------
# 5. COMMAND-LINE INTERFACE
# ---------------------------------------------------------------------------

MENU = {
    "1": "blog",
    "2": "email",
    "3": "code",
    "4": "social",
}


def _read_multiline(prompt_text):
    """Read input that may span many lines (used for code). Ends on a lone '.'."""
    print(prompt_text)
    lines = []
    while True:
        line = input()
        if line.strip() == ".":
            break
        lines.append(line)
    return "\n".join(lines)


def _collect_inputs(task_key):
    """Ask the user for each input the template needs."""
    template = PROMPT_TEMPLATES[task_key]
    values = {}
    for field, prompt_text, default in template["inputs"]:
        if field == "code":
            values[field] = _read_multiline(f"{prompt_text}:")
            continue
        suffix = f" [{default}]" if default else ""
        answer = input(f"{prompt_text}{suffix}: ").strip()
        values[field] = answer or (default or "")
    return values


def _ask_temperature(task_key):
    """Let the user set the creativity (temperature), or keep the default."""
    default = PROMPT_TEMPLATES[task_key]["default_temperature"]
    answer = input(
        f"Temperature 0.0 (precise) - 1.0 (creative) [{default}]: "
    ).strip()
    if not answer:
        return default
    try:
        value = float(answer)
        return max(0.0, min(1.0, value))   # clamp into range
    except ValueError:
        print("  (not a number - using default)")
        return default


def main():
    print("\n" + "=" * 70)
    print("  AI WRITING ASSISTANT  -  Skill Nexis Week 1 Mini Project")
    print(f"  Provider: {PROVIDER.upper()}")
    print("=" * 70)

    while True:
        print(
            "\nChoose a task:\n"
            "  1. Blog post\n"
            "  2. Email draft\n"
            "  3. Code explanation\n"
            "  4. Social media post\n"
            "  5. Quit"
        )
        choice = input("Enter 1-5: ").strip()

        if choice == "5" or choice.lower() in ("q", "quit", "exit"):
            print("Goodbye!")
            break

        task_key = MENU.get(choice)
        if not task_key:
            print("  Invalid choice, try again.")
            continue

        # --- gather inputs ---
        values = _collect_inputs(task_key)

        # Basic validation: the first input must not be empty.
        first_field = PROMPT_TEMPLATES[task_key]["inputs"][0][0]
        if not values.get(first_field, "").strip():
            print("  You didn't provide the main input. Returning to menu.")
            continue

        temperature = _ask_temperature(task_key)

        # --- generate ---
        print("\nGenerating ...\n")
        try:
            output = generate(task_key, values, temperature)
        except Exception as e:                      # network / key / API errors
            print(f"  Error: {e}")
            continue

        task_name = PROMPT_TEMPLATES[task_key]["name"]
        print(format_output(task_name, output, temperature))

        # --- offer to save ---
        if input("Save this to a file? (y/n): ").strip().lower() == "y":
            path = save_output(task_name, output)
            print(f"  Saved to {path}")


if __name__ == "__main__":
    main()
