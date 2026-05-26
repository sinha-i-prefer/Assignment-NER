"""
Named Entity Recognition (NER) Application
Uses Hugging Face pipeline() API to identify named entities from text.
Detects: Person Names, Organizations, Locations, Dates, and Miscellaneous entities.
"""

import re

import gradio as gr
from transformers import pipeline

# ── Load the NER pipeline ──────────────────────────────────────────────
# Using the default NER model (dbmdz/bert-large-cased-finetuned-conll03-english)
# which supports PER, ORG, LOC, MISC entity types.
ner_pipeline = pipeline(
    "ner",
    model="dbmdz/bert-large-cased-finetuned-conll03-english",
    aggregation_strategy="simple",  # Merge sub-word tokens into full entities
)

# ── Entity label mapping ──────────────────────────────────────────────
ENTITY_LABELS = {
    "PER": "👤 Person",
    "ORG": "🏢 Organization",
    "LOC": "📍 Location",
    "DATE": "📅 Date",
    "MISC": "🏷️ Miscellaneous",
}

ENTITY_COLORS = {
    "PER": "#6366f1",   # Indigo
    "ORG": "#f59e0b",   # Amber
    "LOC": "#10b981",   # Emerald
    "DATE": "#ef4444",   # Red
    "MISC": "#8b5cf6",  # Violet
}

# ── Date detection via regex ──────────────────────────────────────────
# Covers common date formats: "January 15, 2025", "15 Jan 2025",
# "2025-01-15", "01/15/2025", "Q4 2024", month+year, standalone years, etc.
_MONTHS = (
    r"(?:January|February|March|April|May|June|July|August|September|"
    r"October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
)

DATE_PATTERNS = re.compile(
    r"(?:"
    # Month DD, YYYY  or  Month DD YYYY
    rf"{_MONTHS}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s*\d{{2,4}}"
    r"|"
    # DD Month YYYY
    rf"\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTHS}\.?,?\s*\d{{2,4}}"
    r"|"
    # Month YYYY  (e.g. "March 2024")
    rf"{_MONTHS}\.?\s+\d{{4}}"
    r"|"
    # ISO / slash dates: YYYY-MM-DD, DD/MM/YYYY, MM-DD-YYYY, etc.
    r"\d{4}[-/]\d{1,2}[-/]\d{1,2}"
    r"|"
    r"\d{1,2}[-/]\d{1,2}[-/]\d{2,4}"
    r"|"
    # Quarter references: Q1 2024, Q4 2023
    r"Q[1-4]\s*\d{4}"
    r")",
    re.IGNORECASE,
)


def detect_dates(text: str) -> list[dict]:
    """Find date spans in *text* and return them as pseudo-NER results."""
    dates = []
    for m in DATE_PATTERNS.finditer(text):
        dates.append({
            "entity_group": "DATE",
            "word": m.group(),
            "start": m.start(),
            "end": m.end(),
            "score": 1.0,  # Regex match → full confidence
        })
    return dates


def _overlaps(a: dict, b: dict) -> bool:
    """Check if two entity spans overlap."""
    return a["start"] < b["end"] and b["start"] < a["end"]


def extract_entities(text: str):
    """
    Run NER on the input text and return:
      1. A list of highlighted entities (for gr.HighlightedText)
      2. A summary table of all detected entities
    """
    if not text or not text.strip():
        return [], "⚠️ Please enter some text to analyze."

    # Run NER inference
    ner_results = list(ner_pipeline(text))

    # Detect dates via regex and merge (skip if overlapping with NER spans)
    date_entities = detect_dates(text)
    for date_ent in date_entities:
        if not any(_overlaps(date_ent, ner_ent) for ner_ent in ner_results):
            ner_results.append(date_ent)

    # Sort by position in text
    results = sorted(ner_results, key=lambda e: e["start"])

    if not results:
        return [], "No named entities found in the provided text."

    # ── Build highlighted spans for gr.HighlightedText ─────────────
    entities = []
    for ent in results:
        label = ent["entity_group"]
        friendly = ENTITY_LABELS.get(label, label)
        entities.append({
            "entity": friendly,
            "start": ent["start"],
            "end": ent["end"],
        })

    highlighted = {"text": text, "entities": entities}

    # ── Build a Markdown summary table ─────────────────────────────
    rows = []
    for ent in results:
        label = ent["entity_group"]
        color = ENTITY_COLORS.get(label, "#64748b")
        friendly = ENTITY_LABELS.get(label, label)
        badge = (
            f'<span style="background:{color};color:#fff;padding:2px 8px;'
            f'border-radius:12px;font-size:0.85em;">{friendly}</span>'
        )
        confidence = f"{ent['score']:.1%}"
        word = ent["word"]
        rows.append(f"| {word} | {badge} | {confidence} |")

    table_md = (
        "| Entity Text | Category | Confidence |\n"
        "|:---|:---|:---|\n"
        + "\n".join(rows)
    )

    # ── Summary statistics ─────────────────────────────────────────
    from collections import Counter

    counts = Counter(ent["entity_group"] for ent in results)
    stats_parts = []
    for label, count in counts.most_common():
        friendly = ENTITY_LABELS.get(label, label)
        stats_parts.append(f"**{friendly}**: {count}")

    stats_md = "&nbsp;&nbsp;|&nbsp;&nbsp;".join(stats_parts)
    summary = f"### 📊 Summary\n{stats_md}\n\n---\n\n{table_md}"

    return highlighted, summary


# ── Example texts ─────────────────────────────────────────────────────
EXAMPLES = [
    [
        "Elon Musk, the CEO of Tesla and SpaceX, announced a new factory "
        "in Austin, Texas on January 15, 2025. The project is backed by "
        "NASA and the European Space Agency."
    ],
    [
        "Sundar Pichai leads Google, a subsidiary of Alphabet Inc., "
        "headquartered in Mountain View, California. He spoke at the "
        "World Economic Forum in Davos, Switzerland."
    ],
    [
        "The Nobel Prize in Literature was awarded to Olga Tokarczuk "
        "by the Swedish Academy in Stockholm. She is a celebrated "
        "Polish author known for her novel 'Flights'."
    ],
    [
        "Prime Minister Narendra Modi inaugurated the new Parliament "
        "building in New Delhi on May 28, 2023. The ceremony was "
        "attended by leaders from the BJP and Indian National Congress."
    ],
    [
        "Apple Inc. reported record revenue in Q4 2024. Tim Cook "
        "credited strong iPhone sales in China and the launch of "
        "Apple Vision Pro at WWDC in Cupertino."
    ],
]

# ── Custom CSS ────────────────────────────────────────────────────────
CUSTOM_CSS = """
/* ── Global ──────────────────────────────── */
.gradio-container {
    max-width: 960px !important;
    margin: auto;
}

/* ── Header ──────────────────────────────── */
#header-html {
    text-align: center;
    padding: 1.5rem 1rem 0.5rem;
}
#header-html h1 {
    font-size: 2.2rem;
    background: linear-gradient(135deg, #6366f1, #8b5cf6, #a78bfa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.25rem;
}
#header-html p {
    opacity: 0.7;
    font-size: 1rem;
    margin-top: 0;
}

/* ── Entity colors in highlighted text ───── */
.entity-PER  { background: #6366f1 !important; color: #fff !important; }
.entity-ORG  { background: #f59e0b !important; color: #fff !important; }
.entity-LOC  { background: #10b981 !important; color: #fff !important; }
.entity-DATE { background: #ef4444 !important; color: #fff !important; }
.entity-MISC { background: #8b5cf6 !important; color: #fff !important; }

/* ── Cards ───────────────────────────────── */
.result-card {
    border-radius: 12px;
    padding: 1rem;
}

/* ── Legend badges ───────────────────────── */
#legend-html span {
    display: inline-block;
    padding: 4px 14px;
    border-radius: 20px;
    color: #fff;
    font-weight: 600;
    font-size: 0.85rem;
    margin: 0 4px;
}

/* ── Footer ──────────────────────────────── */
#footer-html {
    text-align: center;
    padding: 0.5rem;
    opacity: 0.5;
    font-size: 0.85rem;
}
"""

# ── Build Gradio Interface ────────────────────────────────────────────
with gr.Blocks(
    css=CUSTOM_CSS,
    theme=gr.themes.Soft(
        primary_hue="indigo",
        secondary_hue="violet",
        neutral_hue="slate",
        font=gr.themes.GoogleFont("Inter"),
    ),
    title="NER · Named Entity Recognition",
) as demo:

    # Header
    gr.HTML(
        """
        <div id="header-html">
            <h1>🔍 Named Entity Recognition</h1>
            <p>Identify people, organizations, locations &amp; more using
            a fine-tuned BERT model</p>
        </div>
        """,
    )

    # Legend
    gr.HTML(
        """
        <div id="legend-html" style="text-align:center; margin-bottom:0.75rem;">
            <span style="background:#6366f1;">👤 Person</span>
            <span style="background:#f59e0b;">🏢 Organization</span>
            <span style="background:#10b981;">📍 Location</span>
            <span style="background:#ef4444;">📅 Date</span>
            <span style="background:#8b5cf6;">🏷️ Miscellaneous</span>
        </div>
        """
    )

    # Input
    with gr.Row():
        txt_input = gr.Textbox(
            label="Enter text to analyze",
            placeholder="Type or paste any sentence here…",
            lines=5,
            elem_id="input-text",
        )

    # Buttons
    with gr.Row():
        btn_analyze = gr.Button(
            "🚀 Analyze Entities",
            variant="primary",
            size="lg",
            elem_id="btn-analyze",
        )
        btn_clear = gr.ClearButton(
            value="🗑️ Clear",
            size="lg",
            elem_id="btn-clear",
        )

    # Outputs
    with gr.Row():
        with gr.Column():
            highlighted_output = gr.HighlightedText(
                label="Detected Entities",
                combine_adjacent=True,
                show_legend=False,
                elem_classes=["result-card"],
            )
    with gr.Row():
        with gr.Column():
            summary_output = gr.Markdown(
                label="Entity Summary",
                elem_classes=["result-card"],
            )

    # Examples
    gr.Examples(
        examples=EXAMPLES,
        inputs=txt_input,
        label="📝 Try an example",
    )

    # Wire events
    btn_analyze.click(
        fn=extract_entities,
        inputs=txt_input,
        outputs=[highlighted_output, summary_output],
    )
    txt_input.submit(
        fn=extract_entities,
        inputs=txt_input,
        outputs=[highlighted_output, summary_output],
    )
    btn_clear.add([txt_input, highlighted_output, summary_output])

    # Footer
    gr.HTML(
        '<div id="footer-html">Powered by 🤗 Hugging Face Transformers '
        "· Model: <code>dbmdz/bert-large-cased-finetuned-conll03-english</code></div>"
    )


# ── Launch ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    demo.launch()
