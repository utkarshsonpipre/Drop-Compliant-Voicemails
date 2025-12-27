import os
import glob
import json
from main import VoicemailDropDetector

def run_batch_analysis():
    # Directory containing voicemails
    voicemail_dir = "Voicemails - SWE Intern"
    wav_files = sorted(glob.glob(os.path.join(voicemail_dir, "*.wav")))
    
    if not wav_files:
        print(f"No .wav files found in {voicemail_dir}")
        return

    print(f"Found {len(wav_files)} files to process...")
    
    detector = VoicemailDropDetector()
    results = []

    for file_path in wav_files:
        print(f"\nProcessing: {os.path.basename(file_path)}")
        try:
            result = detector.analyze(file_path)
            result['file'] = os.path.basename(file_path)
            results.append(result)
            
            # Print simplified result for immediate feedback
            print(f"  -> Trigger: {result['trigger']}")
            print(f"  -> Drop Time: {result['drop_timestamp_ms']}ms")
            print(f"  -> Confidence: {result['confidence']}")
            print(f"  -> Transcript snippet: {result['transcript'][:50]}...")
            
        except Exception as e:
            print(f"  -> ERROR: {e}")
            results.append({
                'file': os.path.basename(file_path),
                'error': str(e)
            })

    # Save full results
    with open("batch_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\nSaved full results to batch_results.json")

if __name__ == "__main__":
    run_batch_analysis()


