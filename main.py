import os
import json
import threading
import queue
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from dotenv import load_dotenv
import numpy as np
import scipy.io.wavfile as wav
from deepgram import DeepgramClient
from deepgram.core.events import EventType
from groq import Groq

load_dotenv()
# Configuration Parameters
CHUNK_MS = 50                    # Process 50ms chunks (simulates real-time)
SAMPLE_RATE = 8000               # Standard telephony sample rate

# Beep Detection
BEEP_MIN_FREQ = 400              # Hz - minimum beep frequency
BEEP_MAX_FREQ = 1200             # Hz - maximum beep frequency
BEEP_PURITY_THRESHOLD = 0.95    # 95% energy in dominant frequency (Increased to exclude speech)
BEEP_MIN_DURATION_MS = 250       # Beep must last 250ms+
BEEP_AMPLITUDE_THRESHOLD = 0.02  # Minimum amplitude to analyze

# Silence Detection
SILENCE_THRESHOLD = 0.01         # RMS below this is silence
SILENCE_DURATION_MS = 1100      # 1100ms silence triggers LLM check

# LLM
LLM_CONFIDENCE_THRESHOLD = 0.7   # Minimum confidence to accept

# Drop Timing Offsets
BEEP_DROP_OFFSET_MS = 100        # Drop 100ms after beep
LLM_DROP_OFFSET_MS = 300         # Drop 300ms after LLM confirms
SILENCE_DROP_OFFSET_MS = 500     # Drop 500ms after silence

@dataclass
class SharedState:
    """Thread-safe state shared between pipelines."""
    lock: threading.Lock = field(default_factory=threading.Lock)
    done: bool = False
    drop_ms: Optional[float] = None
    trigger: Optional[str] = None
    transcript: str = ""
    words: List[Dict] = field(default_factory=list)
    last_word_end_ms: float = 0
    current_time_ms: float = 0
    confidence: float = 0.0
    
    def set_result(self, trigger: str, drop_ms: float, confidence: float = 1.0) -> bool:
        """Set result atomically. First caller wins."""
        with self.lock:
            if self.done:
                return False  # Already set by other pipeline
            self.done = True
            self.trigger = trigger
            self.drop_ms = drop_ms
            self.confidence = confidence
            return True
    
    def update_transcript(self, transcript: str, words: List[Dict]):
        """Update transcript from STT thread."""
        with self.lock:
            self.transcript = transcript
            self.words = words
            if words:
                self.last_word_end_ms = words[-1].get('end', 0) * 1000

class BeepDetector:
    """Detects voicemail beep tones using FFT analysis."""
    
    def __init__(self, sample_rate: int):
        self.sample_rate = sample_rate
        self.beep_start_ms = None
        
    def process_chunk(self, audio_chunk: np.ndarray, current_time_ms: float) -> Optional[float]:
        """
        Process a single audio chunk. Returns beep end time if detected.
        """
        # Check amplitude threshold
        rms = np.sqrt(np.mean(audio_chunk ** 2))
        if rms < BEEP_AMPLITUDE_THRESHOLD:
            # Low amplitude - check if beep just ended
            if self.beep_start_ms is not None:
                beep_duration = current_time_ms - self.beep_start_ms
                if beep_duration >= BEEP_MIN_DURATION_MS:
                    beep_end = current_time_ms
                    self.beep_start_ms = None
                    return beep_end  # BEEP DETECTED!
                self.beep_start_ms = None
            return None
        
        # FFT analysis
        is_beep, dominant_freq, purity = self._analyze_frequency(audio_chunk)
        
        if is_beep:
            if self.beep_start_ms is None:
                self.beep_start_ms = current_time_ms
            # print(f"DEBUG: Beep candidate at {current_time_ms}ms | Freq: {dominant_freq} | Purity: {purity}")
        else:
            if self.beep_start_ms is not None:
                beep_duration = current_time_ms - self.beep_start_ms
                # print(f"DEBUG: Beep ended at {current_time_ms}ms. Duration: {beep_duration}ms")
                if beep_duration >= BEEP_MIN_DURATION_MS:
                    beep_end = current_time_ms
                    self.beep_start_ms = None
                    return beep_end  # BEEP DETECTED!
                self.beep_start_ms = None
        
        return None
    
    def _analyze_frequency(self, audio_chunk: np.ndarray) -> Tuple[bool, float, float]:
        """FFT analysis to find dominant frequency and purity."""
        # Apply Hanning window
        windowed = audio_chunk * np.hanning(len(audio_chunk))
        
        # Compute FFT
        fft = np.fft.rfft(windowed)
        magnitudes = np.abs(fft)
        frequencies = np.fft.rfftfreq(len(audio_chunk), 1 / self.sample_rate)
        
        # Find dominant frequency
        if len(magnitudes) == 0:
             return False, 0.0, 0.0

        dominant_idx = np.argmax(magnitudes)
        dominant_freq = frequencies[dominant_idx]
        
        # Calculate purity (energy concentration in ±50Hz band)
        total_energy = np.sum(magnitudes ** 2)
        freq_band_hz = 50
        freq_resolution = frequencies[1] - frequencies[0]
        if freq_resolution == 0:
            return False, 0.0, 0.0
            
        band_width = int(freq_band_hz / freq_resolution)
        
        start_idx = max(0, dominant_idx - band_width)
        end_idx = min(len(magnitudes), dominant_idx + band_width + 1)
        band_energy = np.sum(magnitudes[start_idx:end_idx] ** 2)
        
        purity = band_energy / total_energy if total_energy > 0 else 0
        
        # Check beep criteria
        is_beep = (
            BEEP_MIN_FREQ <= dominant_freq <= BEEP_MAX_FREQ and
            purity >= BEEP_PURITY_THRESHOLD
        )
        
        return is_beep, dominant_freq, purity

class SilenceDetector:
    """Detects prolonged silence after speech."""
    
    def __init__(self):
        self.silence_start_ms = None
        self.had_speech = False
        
    def process_chunk(self, audio_chunk: np.ndarray, current_time_ms: float) -> Optional[float]:
        """Returns silence duration if threshold exceeded."""
        rms = np.sqrt(np.mean(audio_chunk ** 2))
        
        if rms < SILENCE_THRESHOLD:
            if self.silence_start_ms is None:
                self.silence_start_ms = current_time_ms
            
            silence_duration = current_time_ms - self.silence_start_ms
            
            # Only trigger after we've had speech (not leading silence)
            if self.had_speech and silence_duration >= SILENCE_DURATION_MS:
                return silence_duration
        else:
            self.silence_start_ms = None
            self.had_speech = True
            
        return None

class GreetingEndDetector:
    """Uses LLM to detect end-of-greeting phrases."""
    
    def __init__(self):
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            self.groq_client = None 
        else:
            self.groq_client = Groq(api_key=api_key)
        self.last_checked_transcript = ""
        
    def check_greeting_end(self, transcript: str, last_words: str) -> Dict:
        """
        Returns: {"is_end": bool, "confidence": float, "end_phrase": str}
        """
        if not self.groq_client:
            return {"is_end": False, "confidence": 0, "end_phrase": ""}

        if not transcript or transcript == self.last_checked_transcript:
            return {"is_end": False, "confidence": 0, "end_phrase": ""}
        
        self.last_checked_transcript = transcript
        
        prompt = f"""You are analyzing a voicemail greeting to detect when it ends.

TRANSCRIPT SO FAR: "{transcript}"
LAST WORDS SPOKEN: "{last_words}"

Common end-of-greeting phrases include:
- "leave a message" / "leave me a message" / "leave your message"
- "after the beep" / "after the tone" / "at the beep"
- "record your message"
- "I'll get back to you" / "call you back"
- "thank you" / "thanks" (at the end)
- "goodbye" / "bye"
- "is available" / "not available"

Respond with ONLY a JSON object:
{{"is_end": true/false, "confidence": 0.0-1.0, "end_phrase": "phrase or empty"}}"""

        try:
            response = self.groq_client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=200
            )
            
            content = response.choices[0].message.content.strip()
            if content.startswith("```json"):
                content = content[7:-3]
            elif content.startswith("```"):
                content = content[3:-3]
                
            result = json.loads(content)
            return result
        except Exception as e:
            print(f"LLM Error: {e}")
            return {"is_end": False, "confidence": 0, "end_phrase": ""}

class VoicemailDropDetector:
    def __init__(self):
        self.deepgram_client = DeepgramClient(api_key=os.environ.get("DEEPGRAM_API_KEY"))
        self.greeting_detector = GreetingEndDetector()

    def _load_audio(self, audio_path: str) -> Tuple[np.ndarray, int, float]:
        """Load audio file and normalize to float32."""
        sample_rate, data = wav.read(audio_path)
        
        # Convert to float32 [-1, 1]
        if data.dtype == np.int16:
            data = data.astype(np.float32) / 32768.0
        elif data.dtype == np.float32:
            pass
        else:
             data = data.astype(np.float32) / (np.iinfo(data.dtype).max)

        # Ensure mono
        if len(data.shape) > 1:
            data = np.mean(data, axis=1)
            
        duration_ms = (len(data) / sample_rate) * 1000
        return data, sample_rate, duration_ms

    def _stt_pipeline(self, audio_queue: queue.Queue, state: SharedState, sample_rate: int, ready_event: threading.Event):
        """Deepgram STT pipeline in separate thread."""
        
        transcript_parts = []
        current_interim_transcript = ""
        final_words = []
        interim_words = []
        
        try:
            # Create a Deepgram connection using context manager
            with self.deepgram_client.listen.v1.connect(
                model="nova-2",
                encoding="linear16",
                sample_rate=str(sample_rate),
                channels="1",
                punctuate="true",
                interim_results="true",
                endpointing="1000",
                smart_format="true"
            ) as connection:
            
                def on_open(event, **kwargs):
                    ready_event.set()

                def on_message(result, **kwargs):
                    nonlocal transcript_parts, current_interim_transcript, final_words, interim_words
                    
                    if not result.channel:
                         return

                    channel = result.channel
                    alternatives = channel.alternatives
                    
                    if alternatives:
                        transcript = alternatives[0].transcript
                        
                        # Handle words
                        words = alternatives[0].words if alternatives[0].words else []
                        word_list = []
                        for w in words:
                            word_list.append({
                                'word': w.word,
                                'start': w.start,  # seconds
                                'end': w.end       # seconds
                            })
                        
                        if result.is_final:
                            transcript_parts.append(transcript)
                            current_interim_transcript = ""
                            final_words.extend(word_list)
                            interim_words = []
                        else:
                            current_interim_transcript = transcript
                            interim_words = word_list
                        
                        full_transcript = " ".join([t for t in transcript_parts + [current_interim_transcript] if t]).strip()
                        all_words = final_words + interim_words
                        
                        # Update shared state
                        state.update_transcript(full_transcript, all_words)
                        
                        # Check speech_final (Deepgram detected 500ms pause)
                        is_speech_final = result.speech_final
                        if is_speech_final and not state.done:
                            # Trigger LLM check
                            words_text = full_transcript.split()
                            last_words = " ".join(words_text[-5:]) if words_text else ""
                            llm_result = self.greeting_detector.check_greeting_end(
                                full_transcript,
                                last_words
                            )
                            
                            if llm_result.get("is_end") and llm_result.get("confidence", 0) >= LLM_CONFIDENCE_THRESHOLD:
                                last_word_end = all_words[-1]['end'] * 1000 if all_words else 0 # ms
                                drop_time = last_word_end + LLM_DROP_OFFSET_MS
                                state.set_result("LLM", drop_time, llm_result.get("confidence", 0))

                def on_error(error, **kwargs):
                    print(f"Deepgram error: {error}")

                # Register handlers
                connection.on(EventType.OPEN, on_open)
                connection.on(EventType.MESSAGE, on_message)
                connection.on(EventType.ERROR, on_error)

                # Start listening thread to process events
                listening_thread = threading.Thread(target=connection.start_listening)
                listening_thread.start()

                # Send audio chunks
                while True:
                    chunk = audio_queue.get()
                    if chunk is None:  # End signal
                        break
                    if not state.done:
                        connection.send_media(chunk)
                
                # Connection closes when exiting context, but we can wait for listener if needed
                # listening_thread.join(timeout=1.0) 
            
        except Exception as e:
            print(f"STT Pipeline Error: {e}")

    def analyze(self, audio_path: str) -> Dict:
        """
        Main analysis loop - streams audio 
        """
        # Load audio
        audio_data, sample_rate, duration_ms = self._load_audio(audio_path)
        
        # Initialize
        state = SharedState()
        beep_detector = BeepDetector(sample_rate=sample_rate)
        silence_detector = SilenceDetector()
        audio_queue = queue.Queue()
        stt_ready = threading.Event()
        
        # Start STT thread
        stt_thread = threading.Thread(
            target=self._stt_pipeline,
            args=(audio_queue, state, sample_rate, stt_ready)
        )
        stt_thread.start()
        
        # Wait for Deepgram connection to be ready (with timeout)
        stt_ready.wait(timeout=5.0)
        
        # Chunk sizes
        beep_chunk_samples = int(sample_rate * 50 / 1000)   # 50ms for beep detection
        stt_chunk_samples = int(sample_rate * 200 / 1000)  # 200ms for STT
        
        stt_buffer = np.array([], dtype=np.float32)
        
        # Stream audio chunk-by-chunk
        for i in range(0, len(audio_data), beep_chunk_samples):
            if state.done:
                break
                
            chunk = audio_data[i:i + beep_chunk_samples]
            if len(chunk) == 0:
                break
                
            current_time_ms = (i / sample_rate) * 1000
            
            # Buffer for STT (larger chunks)
            stt_buffer = np.concatenate([stt_buffer, chunk])
            if len(stt_buffer) >= stt_chunk_samples:
                # Convert normalized float audio to 16-bit PCM bytes
                audio_bytes = (stt_buffer * 32767).astype(np.int16).tobytes()
                audio_queue.put(audio_bytes)
                stt_buffer = np.array([], dtype=np.float32)
            
            # PIPELINE 1: Beep Detection
            beep_end_ms = beep_detector.process_chunk(chunk, current_time_ms)
            if beep_end_ms is not None:
                drop_time = beep_end_ms + BEEP_DROP_OFFSET_MS
                state.set_result("BEEP", drop_time, confidence=0.98)
                break
            
            # PIPELINE 2: Silence Detection → LLM
            silence_duration = silence_detector.process_chunk(chunk, current_time_ms)
            if silence_duration and silence_duration >= SILENCE_DURATION_MS:
                transcript = state.transcript
                if transcript:
                    last_words = " ".join(transcript.split()[-5:])
                    llm_result = self.greeting_detector.check_greeting_end(transcript, last_words)
                    if llm_result.get("is_end") and llm_result.get("confidence", 0) >= LLM_CONFIDENCE_THRESHOLD:
                        last_word_end = state.last_word_end_ms
                        drop_time = last_word_end + LLM_DROP_OFFSET_MS
                        state.set_result("LLM", drop_time, llm_result.get("confidence", 0))
                        break
            
            # Small delay to simulate real-time processing
            time.sleep(0.05)
        
        # Cleanup
        audio_queue.put(None)
        stt_thread.join(timeout=3.0)
        
        return {
            "drop_timestamp_ms": state.drop_ms,
            "trigger": state.trigger,
            "confidence": state.confidence,
            "transcript": state.transcript
        }

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python core_logic.py <audio_file>")
        test_file = "Voicemails - SWE Intern/vm1_output.wav"
        if os.path.exists(test_file):
            print(f"Running on default test file: {test_file}")
            detector = VoicemailDropDetector()
            result = detector.analyze(test_file)
            print(json.dumps(result, indent=2))
        else:
            sys.exit(1)
    else:
        audio_file = sys.argv[1]
        if not os.path.exists(audio_file):
            print(f"File not found: {audio_file}")
            sys.exit(1)
            
        detector = VoicemailDropDetector()
        result = detector.analyze(audio_file)
        print(json.dumps(result, indent=2))
