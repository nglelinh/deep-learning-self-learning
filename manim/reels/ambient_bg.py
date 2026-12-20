"""Synthesize gentle, warm ambient piano-pad background music for course reels."""
import math
import wave
import numpy as np


def make_ambient_wav(wav_path, duration_sec, sr=44100, seed=42):
    n = int(round(duration_sec * sr))
    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)

    # Warm space-math progression: Cmaj9 -> Am9 -> Fmaj9 -> G6 (each bar = 6.0s)
    chords = [
        [130.81, 196.00, 246.94, 293.66, 329.63],  # Cmaj9
        [110.00, 164.81, 220.00, 246.94, 329.63],  # Am9
        [87.31,  174.61, 220.00, 261.63, 329.63],  # Fmaj9
        [98.00,  196.00, 246.94, 293.66, 329.63],  # G6
    ]
    bar_len = 6.0
    n_bars = int(math.ceil(duration_sec / bar_len))

    for b in range(n_bars):
        t0 = b * bar_len
        t1 = min(duration_sec, (b + 1) * bar_len)
        i0 = int(t0 * sr)
        i1 = int(t1 * sr)
        if i1 <= i0:
            continue
        lt = np.linspace(0.0, (i1 - i0) / sr, i1 - i0, endpoint=False)
        env = np.sin(math.pi * np.clip(lt / bar_len, 0.0, 1.0)) ** 0.75
        notes = chords[b % len(chords)]
        for k, f in enumerate(notes):
            amp = 0.085 if k == 0 else (0.055 if k < 3 else 0.035)
            w_l = amp * (np.sin(2 * math.pi * f * lt) + 0.18 * np.sin(2 * math.pi * (2 * f) * lt))
            w_r = amp * (np.sin(2 * math.pi * (f * 1.0022) * lt + 0.4) + 0.18 * np.sin(2 * math.pi * (2 * f * 1.0015) * lt))
            left[i0:i1] += w_l * env
            right[i0:i1] += w_r * env

        for step in range(4):
            nt0 = t0 + step * 1.5
            if nt0 >= duration_sec - 0.5:
                break
            ni0 = int(nt0 * sr)
            n_dur = min(3.2, duration_sec - nt0)
            ni1 = min(n, ni0 + int(n_dur * sr))
            nt = np.linspace(0.0, (ni1 - ni0) / sr, ni1 - ni0, endpoint=False)
            f_arp = notes[(step + 2) % len(notes)] * (2.0 if step % 2 == 1 else 1.0)
            arp_env = (1.0 - np.exp(-nt / 0.035)) * np.exp(-nt / 1.15)
            tone = 0.042 * (np.sin(2 * math.pi * f_arp * nt) + 0.12 * np.sin(2 * math.pi * 2 * f_arp * nt)) * arp_env
            pan_l = 0.65 if step % 2 == 0 else 0.35
            left[ni0:ni1] += tone * pan_l
            right[ni0:ni1] += tone * (1.0 - pan_l)

    fi = min(n, int(1.5 * sr))
    fo = min(n, int(2.0 * sr))
    fade = np.ones(n, dtype=np.float64)
    if fi > 0:
        fade[:fi] *= np.linspace(0.0, 1.0, fi) ** 1.5
    if fo > 0:
        fade[-fo:] *= np.linspace(1.0, 0.0, fo) ** 1.5
    left *= fade
    right *= fade

    peak = max(1e-6, float(np.max(np.abs(np.concatenate([left, right])))))
    gain = 0.18 / peak
    stereo = np.stack([left * gain, right * gain], axis=1)
    pcm = np.clip(stereo * 32767.0, -32767, 32767).astype(np.int16)

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
