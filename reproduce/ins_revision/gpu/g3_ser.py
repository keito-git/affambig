"""
g3_ser.py  (INS-D-26-9341 revision; R1 comment 5 - more than one speech model)

Runs public SUPERB emotion-recognition checkpoints (4 classes: neu, hap, ang, sad; Apache-2.0)
on all CREMA-D clips and stores the 4-class softmax output:
  superb/wav2vec2-base-superb-er   (the model of the submitted paper; re-run for identical pipeline)
  superb/hubert-base-superb-er
  superb/hubert-large-superb-er
  superb/wav2vec2-large-superb-er
Audio: CREMA-D .flv decoded with ffmpeg to 16 kHz mono.

Usage: python g3_ser.py [--smoke]
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

ROOT = Path("/root/ins_aura_rev1")
AUDIO = ROOT / "cremad_audio"
MODELS = ["superb/wav2vec2-base-superb-er", "superb/hubert-base-superb-er",
          "superb/hubert-large-superb-er", "superb/wav2vec2-large-superb-er"]
SMOKE = "--smoke" in sys.argv


def decode(path: Path) -> np.ndarray:
    import imageio_ffmpeg
    raw = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "quiet", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", "16000", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def main():
    torch.cuda.set_per_process_memory_fraction(0.20, 0)
    t0 = time.time()
    files = sorted(AUDIO.rglob("*.flv")) or sorted(AUDIO.rglob("*.wav"))
    if SMOKE:
        files = files[:8]
    print("clips:", len(files), flush=True)
    wavs = {f.stem: decode(f) for f in files}
    print("decoded", time.time() - t0, flush=True)
    out = ROOT / "out"
    out.mkdir(exist_ok=True)
    meta = {}
    for name in MODELS:
        fe = AutoFeatureExtractor.from_pretrained(name)
        model = AutoModelForAudioClassification.from_pretrained(name).cuda().eval()
        labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
        probs = np.zeros((len(wavs), len(labels)))
        with torch.no_grad():
            for i, (k, w) in enumerate(wavs.items()):
                x = fe(w, sampling_rate=16000, return_tensors="pt").input_values.cuda()
                probs[i] = torch.softmax(model(x).logits[0].float(), -1).cpu().numpy()
        tag = name.split("/")[1] + ("_smoke" if SMOKE else "")
        np.savez(out / f"ser_{tag}_cremad.npz", file_names=np.array(list(wavs.keys())), probs=probs,
                 label_names=np.array(labels))
        meta[name] = dict(labels=labels, runtime_s=time.time() - t0)
        print(name, labels, time.time() - t0, flush=True)
        del model
        torch.cuda.empty_cache()
    json.dump(dict(models=meta, n_clips=len(wavs), torch=torch.__version__, gpu=torch.cuda.get_device_name(0)),
              open(out / f"g3_envlog{'_smoke' if SMOKE else ''}.json", "w"), indent=2)


if __name__ == "__main__":
    main()
