"""
AI Writing Assistant - Streamlit GUI
Skill Nexis | LLM Development | Week 1 Mini Project

A browser-based interface for the same assistant.

Run with:   streamlit run app.py
"""

import streamlit as st

from ai_writing_assistant import PROMPT_TEMPLATES, generate, PROVIDER

st.set_page_config(page_title="AI Writing Assistant", page_icon="✍️")

st.title("✍️ AI Writing Assistant")
st.caption(f"Skill Nexis - Week 1 Mini Project  |  Provider: {PROVIDER.upper()}")

# --- Sidebar: pick the task ---
task_labels = {v["name"]: k for k, v in PROMPT_TEMPLATES.items()}
chosen_label = st.sidebar.radio("Choose a task", list(task_labels.keys()))
task_key = task_labels[chosen_label]
template = PROMPT_TEMPLATES[task_key]

st.subheader(template["name"])

# --- Inputs defined by the template ---
values = {}
for field, prompt_text, default in template["inputs"]:
    if field == "code":
        values[field] = st.text_area(prompt_text, height=200)
    else:
        values[field] = st.text_input(prompt_text, value=default or "")

# --- Temperature control ---
temperature = st.slider(
    "Temperature  (0 = precise, 1 = creative)",
    min_value=0.0,
    max_value=1.0,
    value=float(template["default_temperature"]),
    step=0.1,
)

# --- Generate ---
if st.button("Generate", type="primary"):
    first_field = template["inputs"][0][0]
    if not values.get(first_field, "").strip():
        st.warning("Please fill in the main input first.")
    else:
        with st.spinner("Generating..."):
            try:
                output = generate(task_key, values, temperature)
                st.markdown("### Result")
                st.markdown(output)
                st.caption(f"{len(output.split())} words · temperature={temperature}")
                st.download_button(
                    "Download as .md",
                    data=f"# {template['name']}\n\n{output}\n",
                    file_name=f"{task_key}_output.md",
                    mime="text/markdown",
                )
            except Exception as e:
                st.error(f"Error: {e}")
