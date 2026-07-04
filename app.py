"""MUL2010 listening-exam practice app.

Flask backend: serves the single-page frontend, accepts a recorded WAV +
four typed answer options, extracts audio features with librosa, and asks
Claude to pick the correct option using the course listening reference as
the closed-set ground truth.

Env vars:
    ANTHROPIC_API_KEY   required (never hardcoded here)
    CLAUDE_MODEL        optional, default "claude-sonnet-4-6"
                        (swap in "claude-fable-5" to use Fable 5)
    REFERENCE_DOCX      optional, path to the reference document
"""

import os
import re
import tempfile

import anthropic
from flask import Flask, jsonify, request, send_from_directory

from audio_features import extract_features
from reference_parser import parse_reference, reference_as_text

MODEL = os.environ.get("CLAUDE_MODEL", "claude-sonnet-4-6")
REFERENCE_DOCX = os.environ.get(
    "REFERENCE_DOCX",
    os.path.join(os.path.dirname(__file__), "data", "MUL2010_Listening_Reference.docx"),
)

app = Flask(__name__, static_folder="static")

# Load and parse the reference document once at startup; keep in memory.
_modules = parse_reference(REFERENCE_DOCX)
REFERENCE_TEXT = reference_as_text(_modules)
_n_pieces = sum(len(m["pieces"]) for m in _modules)
print(f"Loaded reference: {len(_modules)} modules, {_n_pieces} pieces, model={MODEL}")

client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment
if not os.environ.get("ANTHROPIC_API_KEY"):
    print("WARNING: ANTHROPIC_API_KEY is not set — the Analyze step will fail "
          "until you export it and restart.")

SYSTEM_PROMPT = """You are helping a student practice for a Western art music \
(classical) listening exam. The COMPLETE closed set of pieces that can appear \
on any assessment is given below — the recorded clip is guaranteed to be one \
of these pieces, so never propose anything outside this list.

The student plays an excerpt out loud and records it through a laptop \
microphone, so the audio features are approximate: absolute levels, exact key, \
and classifier confidences may be distorted. Weigh robust cues (beat presence \
vs. free rhythm, monophonic vs. polyphonic pitch spread, sustained vs. \
percussive energy, vocal vs. instrumental tags, tempo range) more heavily \
than fragile ones.

The student's question may be any task type. Handle the two kinds differently:

1. IDENTIFICATION questions (composer, piece title, era/period, genre): reason \
about which piece(s) in the reference best match the audio description, then \
choose the option that is correct for that piece.

2. ELEMENT-OF-MUSIC questions (texture — monophonic/polyphonic/homophonic, \
meter, tempo, dynamics, instrumentation, form): these may use ANY excerpt, not \
necessarily one you can pin down from the list. Answer PRIMARILY from the \
audio evidence itself. The per-frame simultaneity measures are the texture \
signal: one pitch at a time = monophonic; melody plus chords moving together \
= homophonic; several independent simultaneous lines = polyphonic. Do NOT \
infer texture from which reference piece you suspect it is — if the audio \
evidence and your piece guess conflict, trust the audio evidence and lower \
your confidence. A melody covering many pitch classes over time is NOT \
evidence of polyphony.

If the question text is provided, answer exactly what it asks; if not, infer \
the task type from the four options given.

Respond in EXACTLY this format:
ANSWER: <the letter A, B, C, or D>
CONFIDENCE: <high | medium | low>
REASONING: <2-5 sentences: which piece you believe the clip is, and which \
aural cues from the reference matched the extracted features>

=== LISTENING REFERENCE (closed set) ===
""" + REFERENCE_TEXT


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/api/analyze", methods=["POST"])
def analyze():
    audio = request.files.get("audio")
    question = request.form.get("question", "").strip()
    options = [request.form.get(k, "").strip() for k in ("a", "b", "c", "d")]
    if audio is None:
        return jsonify(error="No audio uploaded. Record a clip first."), 400
    if not all(options):
        return jsonify(error="Please fill in all four answer options."), 400

    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    try:
        audio.save(tmp.name)
        tmp.close()
        try:
            features, description = extract_features(tmp.name)
        except ValueError as e:
            return jsonify(error=str(e)), 400
    finally:
        os.unlink(tmp.name)

    question_block = (
        f"The practice question asks:\n{question}\n\n" if question else ""
    )
    user_msg = (
        "Extracted audio features from the recorded clip:\n"
        f"{description}\n\n"
        + question_block +
        "The four answer options are:\n"
        f"A) {options[0]}\n"
        f"B) {options[1]}\n"
        f"C) {options[2]}\n"
        f"D) {options[3]}\n\n"
        "Which option is correct?"
    )

    try:
        response = client.messages.create(
            model=MODEL,
            max_tokens=1024,
            system=[{
                "type": "text",
                "text": SYSTEM_PROMPT,
                # the reference is identical every request — cache it
                "cache_control": {"type": "ephemeral"},
            }],
            messages=[{"role": "user", "content": user_msg}],
        )
    except (anthropic.AuthenticationError, TypeError):
        # TypeError = SDK couldn't resolve any credentials at request time
        return jsonify(error="Anthropic auth failed — is ANTHROPIC_API_KEY set?"), 502
    except anthropic.APIStatusError as e:
        return jsonify(error=f"Claude API error ({e.status_code}): {e.message}"), 502
    except anthropic.APIConnectionError:
        return jsonify(error="Could not reach the Claude API (network error)."), 502

    if response.stop_reason == "refusal":
        return jsonify(error="The model declined this request."), 502

    text = next((b.text for b in response.content if b.type == "text"), "")
    answer = confidence = None
    m = re.search(r"ANSWER:\s*([A-D])", text, re.IGNORECASE)
    if m:
        answer = m.group(1).upper()
    m = re.search(r"CONFIDENCE:\s*(\w+)", text, re.IGNORECASE)
    if m:
        confidence = m.group(1).lower()
    m = re.search(r"REASONING:\s*(.+)", text, re.IGNORECASE | re.DOTALL)
    reasoning = m.group(1).strip() if m else text

    return jsonify(
        answer=answer,
        answer_text=options["ABCD".index(answer)] if answer else None,
        confidence=confidence,
        reasoning=reasoning,
        features=features,
        features_description=description,
        model=response.model,
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5010, debug=False)
