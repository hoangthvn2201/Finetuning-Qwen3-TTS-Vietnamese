import os
import argparse
import csv
import librosa
import soundfile as sf
from datasets import load_dataset
from dotenv import load_dotenv
from huggingface_hub import login

load_dotenv()
login(token=os.getenv("HF_TOKEN"))

# ============================
# ⚙ Configuration
# ============================
parser = argparse.ArgumentParser(
    description="Preprocess Vietnamese TTS dataset to create training manifest"
)
parser.add_argument(
    "--output_dir",
    type=str,
    required=True,
    help="Directory where processed manifest and audio files will be saved",
)
parser.add_argument(
    "--dataset_name",
    type=str,
    default="pnnbao-ump/VieNeu-TTS",
    help="Hugging Face dataset name (default: VieNeu-TTS)",
)

args = parser.parse_args()


# ============================
# Load Dataset
# ============================
print("[*] Loading Vietnamese TTS dataset ...")
dataset = load_dataset(args.dataset_name)
print(f"Loaded dataset: {dataset}")

os.makedirs(args.output_dir, exist_ok=True)

# Manifest CSV columns
manifest_file = os.path.join(args.output_dir, "viet_tts_manifest.csv")
csv_fields = ["wav_filename", "text", "phonemized_text", "duration"]

# ============================
# Normalize and Save
# ============================
print("[*] Writing manifest and copying audio files...")

with open(manifest_file, "w", encoding="utf-8", newline="") as csvfile:
    writer = csv.DictWriter(csvfile, fieldnames=csv_fields)
    writer.writeheader()

    for ex in dataset["train"]:
        _id = ex["_id"]
        audio_obj = ex["audio"]
        wav_array = audio_obj["array"]
        sr = audio_obj["sampling_rate"]
        text = ex["text"]
        phonemized = ex["phonemized_text"]
        duration = ex["duration"]

        # Save audio to output_dir (standardized)
        wav_filename = f"{_id}.wav"
        wav_path = os.path.join(args.output_dir, wav_filename)

        # Resample if needed (e.g., to 24kHz)
        if sr != 24000:
            print(f"Resampling {wav_filename} from {sr} to 24000 Hz")
            wav_array = librosa.resample(wav_array, orig_sr=sr, target_sr=24000)
            sr = 24000

        sf.write(wav_path, wav_array, sr)

        # Write to manifest
        writer.writerow(
            {
                "wav_filename": wav_filename,
                "text": text,
                "phonemized_text": phonemized,
                "duration": duration,
            }
        )

print(f"Preprocessing complete! Generated manifest: {manifest_file}")