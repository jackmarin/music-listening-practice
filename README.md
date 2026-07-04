# Music Listening Practice

A local web app that helps music students train their ear. You record a
musical excerpt (played from any device), type in the multiple-choice options
from a practice question, and the app:

1. **Listens** — extracts musical features from the recording with
   [librosa](https://librosa.org) (tempo and pulse clarity, key, per-frame
   pitch simultaneity, harmonic vs. percussive energy, timbre, dynamics);
2. **Translates** — converts those numbers into a plain-language description
   of what the clip *sounds like*;
3. **Reasons** — sends that description to Claude along with the course's
   listening reference (a closed set of 77 works from Gregorian chant to
   post-minimalism), and gets back the answer **with an explanation of which
   aural patterns gave it away**.

The explanation is the point: instead of just telling you "B — Monophonic,"
it teaches you *why* — "only one pitch sounds at a time, the rhythm is free
and unmetered — the hallmarks of chant." Over repeated practice questions,
you learn to hear the patterns yourself.

> Built as a demonstration project for my **Claude Corps fellowship
> application** — an example of using Claude to make specialized education
> more accessible.

## How it works

```
Browser (vanilla JS)                Flask backend                    Claude API
┌─────────────────────┐   WAV     ┌──────────────────────┐  prompt  ┌─────────────┐
│ mic → Web Audio API │ ────────► │ librosa feature      │ ───────► │ closed-set  │
│ → WAV encoded in JS │  + your   │ extraction → plain-  │          │ reasoning + │
│ (no ffmpeg needed)  │  options  │ language description │ ◄─────── │ explanation │
└─────────────────────┘           └──────────────────────┘  answer  └─────────────┘
```

Design decisions worth calling out:

- **Closed-set grounding.** The course reference document (parsed from .docx
  at startup with only the stdlib) is injected as the system prompt, and
  Claude is instructed that every identification answer must come from that
  set. This turns an open-ended "name that tune" problem — where a model can
  hallucinate — into a constrained matching problem it can do reliably.
- **Prompt caching.** The reference text is identical on every request, so
  it's marked with `cache_control` — after the first question, the bulk of
  the prompt is served from cache at ~10% of input cost.
- **Question-type awareness.** Identification questions (composer/era/title)
  use reference matching; element-of-music questions (texture, meter,
  dynamics) are answered from the audio evidence itself, because those
  excerpts may not be from the reference list at all.
- **Honest uncertainty.** Recordings are made mic-to-speaker, so features are
  noisy. The prompt says so, tells Claude which cues are robust vs. fragile,
  and asks for a self-reported confidence level that the UI surfaces as a
  high/medium/low badge.
- **Model-agnostic.** The API call uses only fields every current Claude
  model accepts, so swapping models is a one-line env var — no code changes.

### An iteration story (the monophony bug)

The first version measured pitch content *averaged over the whole clip* — and
confidently called Gregorian chant "polyphonic," because a single melody that
wanders across many notes over 30 seconds covers just as many pitch classes
as multiple simultaneous voices. The fix: measure simultaneity **per frame**
(how many pitches sound *at the same instant*), verified against synthetic
monophonic and 3-voice test clips that the old feature literally could not
tell apart (2.89 vs 3.08 on the old metric; 1.0 vs 3.0 simultaneous pitches
on the new one). The prompt was also updated to warn Claude that pitch
coverage over time is *not* evidence of polyphony. Feature engineering and
prompt engineering had to move together.

## Setup

```bash
git clone <this-repo>
cd mul2010-listening-practice
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## API key (never stored in this repo)

The app reads your Anthropic API key from the environment only — it is never
hardcoded, never typed into the UI, and never written to disk:

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
```

## Run

```bash
python app.py
```

Open http://127.0.0.1:5010, allow microphone access, and work through the
three steps: type the question and options → record the excerpt (15–45 s)
→ analyze.

## Configuration

| Env var | Default | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | — (required) | API authentication |
| `CLAUDE_MODEL` | `claude-sonnet-4-6` | Any Claude model ID (e.g. `claude-fable-5`) |
| `REFERENCE_DOCX` | `data/MUL2010_Listening_Reference.docx` | Swap in a different course's listening reference |

That last variable matters: **the app generalizes to any listening
curriculum**. Point it at a different reference document (module headings +
rows of piece/composer/cues) and the same pipeline serves a different course.

## Optional: pretrained instrument classifier

By default instrumentation is inferred from timbral statistics. For a real
pretrained classifier (PANNs AudioSet CNN14, filtered to orchestral/vocal/
early-music labels):

```bash
pip install torch panns-inference
```

The app auto-detects it and falls back gracefully if absent.

## Limitations

- Mic-to-speaker recording adds room reverb that blurs note boundaries;
  closer mic placement helps a lot.
- Homophonic vs. polyphonic is the hardest distinction — both have multiple
  simultaneous pitches; the difference (do the voices move together or
  independently?) is only partially captured by current features.
- Confidence levels are self-reported by the model, not calibrated
  probabilities — treat "high" as *probably* right.

## Stack

Python 3.9 · Flask · librosa · Anthropic Python SDK · vanilla JS (Web Audio
API, WAV encoded client-side so the backend needs no ffmpeg)
