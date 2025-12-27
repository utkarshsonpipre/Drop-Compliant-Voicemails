# Drop-Compliant Voicemails — Submission

## 1) Code
This submission includes the following runnable code:
- [main.py](main.py) — streaming analysis logic (beep detection + Deepgram STT + optional Groq LLM)
- [run_batch.py](run_batch.py) — runs analysis over all WAV files in `Voicemails - SWE Intern/` and writes `batch_results.json`
- [requirements.txt](requirements.txt) — Python dependencies

## 2) Short paragraph (how the logic works)
When a call goes to voicemail, the system must start the prerecorded compliant message exactly when the consumer’s greeting ends. This solution streams audio in small chunks to simulate a real phone call. In parallel, it (1) detects a voicemail “beep” using FFT-based tone analysis (dominant frequency in a beep band with high purity for a minimum duration), and if detected, drops the message shortly after the beep; and (2) transcribes the audio in real time using Deepgram, then uses prolonged post-speech silence to trigger an LLM check (Groq) that recognizes common end-of-greeting phrases. The earliest high-confidence signal wins (beep or LLM), and the output is the timestamp in milliseconds at which the compliant message should begin.

## 3) Small demo (how to run)
### Setup
1. Create/activate a virtual environment
2. Install deps:
   - `pip install -r requirements.txt`
3. Set environment variables:
   - `DEEPGRAM_API_KEY` (required)
   - `GROQ_API_KEY` (optional; improves no-beep cases)

### Run the demo
- `python run_batch.py`

### Output
- Prints per-file decisions to the terminal
- Writes full structured output to `batch_results.json`
