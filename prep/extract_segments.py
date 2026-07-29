#!/usr/bin/env python3
"""Extract utterance-level clips + aligned IPA/Latin text from the Monpa .eaf files.

For each <session>.eaf, reads the main phonetic transcription tier
(`*_Transcription-txt-twm`, ALIGNABLE_ANNOTATION with time slots) and the
paired Latin tier (`*_Transcription-txt-twm-lat`, REF_ANNOTATION keyed by
ANNOTATION_REF back to the main tier). Slices the matching .wav at each
utterance's time range, resamples to 16kHz mono PCM16, and writes:

  prep/clips_wav16k/<utt_id>.wav
  prep/segments.tsv   (utt_id, session, source_file, start_ms, end_ms,
                        duration_s, ipa_text, lat_text)

Run with an env that has soundfile + librosa, e.g.:
  /N/slate/wencshi/conda_envs/transcriber/bin/python prep/extract_segments.py
"""
import csv
import glob
import os
import xml.etree.ElementTree as ET

import librosa
import soundfile as sf

DATA_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLIPS_DIR = os.path.join(DATA_DIR, "prep", "clips_wav16k")
SEGMENTS_TSV = os.path.join(DATA_DIR, "prep", "segments.tsv")
TARGET_SR = 16000


def parse_eaf(eaf_path):
    tree = ET.parse(eaf_path)
    root = tree.getroot()

    time_slots = {
        ts.attrib["TIME_SLOT_ID"]: int(ts.attrib["TIME_VALUE"])
        for ts in root.find("TIME_ORDER")
        if ts.attrib.get("TIME_VALUE") is not None
    }

    main_tier = None
    for t in root.findall("TIER"):
        tid = t.attrib.get("TIER_ID", "")
        if tid.endswith("Transcription-txt-twm") and t.attrib.get("PARENT_REF") is None:
            if t.findall(".//ALIGNABLE_ANNOTATION"):
                main_tier = t
                break
    if main_tier is None:
        return []
    main_tier_id = main_tier.attrib["TIER_ID"]

    lat_tier = None
    for t in root.findall("TIER"):
        if t.attrib.get("TIER_ID", "").endswith("Transcription-txt-twm-lat") and t.attrib.get(
            "PARENT_REF"
        ) == main_tier_id:
            lat_tier = t
            break

    lat_by_ref = {}
    if lat_tier is not None:
        for ann in lat_tier.iter("REF_ANNOTATION"):
            ref = ann.attrib["ANNOTATION_REF"]
            val = ann.find("ANNOTATION_VALUE")
            lat_by_ref[ref] = (val.text or "").strip() if val is not None else ""

    rows = []
    for ann in main_tier.iter("ALIGNABLE_ANNOTATION"):
        ann_id = ann.attrib["ANNOTATION_ID"]
        start_ms = time_slots[ann.attrib["TIME_SLOT_REF1"]]
        end_ms = time_slots[ann.attrib["TIME_SLOT_REF2"]]
        val = ann.find("ANNOTATION_VALUE")
        ipa_text = (val.text or "").strip() if val is not None else ""
        lat_text = lat_by_ref.get(ann_id, "")
        if not ipa_text or not lat_text:
            continue  # skip utterances missing either transcription
        rows.append((ann_id, start_ms, end_ms, ipa_text, lat_text))

    rows.sort(key=lambda r: r[1])  # by start_ms
    return rows


def slice_and_resample(wav_path, start_ms, end_ms, out_path):
    start_s, end_s = start_ms / 1000.0, end_ms / 1000.0
    info = sf.info(wav_path)
    start_frame = int(start_s * info.samplerate)
    stop_frame = int(end_s * info.samplerate)
    audio, sr = sf.read(wav_path, start=start_frame, stop=stop_frame, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != TARGET_SR:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)
    sf.write(out_path, audio, TARGET_SR, subtype="PCM_16")
    return len(audio) / TARGET_SR


def main():
    os.makedirs(CLIPS_DIR, exist_ok=True)
    eaf_files = sorted(glob.glob(os.path.join(DATA_DIR, "*.eaf")))

    with open(SEGMENTS_TSV, "w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out, delimiter="\t")
        writer.writerow(
            ["utt_id", "session", "source_file", "start_ms", "end_ms", "duration_s", "ipa_text", "lat_text"]
        )

        total_dur = 0.0
        total_n = 0
        for eaf_path in eaf_files:
            stem = os.path.splitext(os.path.basename(eaf_path))[0]
            wav_path = os.path.join(DATA_DIR, stem + ".wav")
            if not os.path.exists(wav_path):
                print(f"WARN: no wav for {eaf_path}, skipping")
                continue

            rows = parse_eaf(eaf_path)
            session = stem.split("_")[1] if "_" in stem else stem
            for ann_id, start_ms, end_ms, ipa_text, lat_text in rows:
                utt_id = f"{stem}_{ann_id}"
                out_clip = os.path.join(CLIPS_DIR, utt_id + ".wav")
                dur_s = slice_and_resample(wav_path, start_ms, end_ms, out_clip)
                writer.writerow(
                    [utt_id, session, stem, start_ms, end_ms, f"{dur_s:.3f}", ipa_text, lat_text]
                )
                total_dur += dur_s
                total_n += 1
            print(f"{stem}: {len(rows)} utterances")

        print(f"\nTOTAL: {total_n} utterances, {total_dur/60:.2f} min")


if __name__ == "__main__":
    main()
