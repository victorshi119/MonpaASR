#!/usr/bin/env python3
"""Track B2: fine-tune Wav2Vec2ForCTC on Monpa IPA phones.

Mirrors the hyperparameters used for the prior CoRSAL wav2vec2-large-xlsr-53
CTC fine-tunes (Dimasa `dis`, Lamkang `lmk`: lr=3e-4, batch=8, grad_accum=2,
weight_decay=0, group_by_length=True — see /N/project/CoRSAL/ASR_models),
but with the step/epoch budget cut way down and eval/checkpointing far more
frequent: those fine-tunes had a much larger training set than Monpa's 305
utterances (~15.8 min), so their 400-epoch budget would just memorize this
data many times over. Uses load_best_model_at_end + early stopping on dev
loss instead of a fixed large step count.

Usage (needs torch+transformers+datasets+soundfile, e.g. corsal_boro env):
  python run_finetune.py --base_model facebook/wav2vec2-xlsr-53-espeak-cv-ft
  python run_finetune.py --base_model facebook/wav2vec2-large-xlsr-53
"""
import argparse
import csv
import json
import os
import shutil
import sys

import numpy as np
import soundfile as sf
import torch
from transformers import (
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    Wav2Vec2CTCTokenizer,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2ForCTC,
    Wav2Vec2Processor,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phone_tokenize import PhoneVocab, is_unclear  # noqa: E402

DATA_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLIPS_DIR = os.path.join(DATA_DIR, "prep", "clips_wav16k")
SPLITS_DIR = os.path.join(DATA_DIR, "prep", "splits")
VOCAB_DIR = os.path.join(os.path.dirname(__file__), "vocab")


def load_rows(split):
    with open(os.path.join(SPLITS_DIR, f"{split}.tsv"), encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if not is_unclear(r["ipa_text"])]
    return rows


class MonpaPhoneDataset(torch.utils.data.Dataset):
    def __init__(self, rows, processor, phone_vocab):
        self.rows = rows
        self.processor = processor
        self.phone_vocab = phone_vocab

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        audio, sr = sf.read(os.path.join(CLIPS_DIR, row["utt_id"] + ".wav"))
        input_values = self.processor(audio, sampling_rate=sr).input_values[0]
        surrogate_text = self.phone_vocab.encode(row["ipa_text"])
        with self.processor.as_target_processor():
            labels = self.processor(surrogate_text).input_ids
        return {"input_values": input_values, "labels": labels}


class DataCollatorCTCWithPadding:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, features):
        input_features = [{"input_values": f["input_values"]} for f in features]
        label_features = [{"input_ids": f["labels"]} for f in features]

        batch = self.processor.pad(input_features, padding=True, return_tensors="pt")
        with self.processor.as_target_processor():
            labels_batch = self.processor.pad(label_features, padding=True, return_tensors="pt")

        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        batch["labels"] = labels
        return batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", default="facebook/wav2vec2-xlsr-53-espeak-cv-ft")
    ap.add_argument("--output_dir", default=os.path.join(os.path.dirname(__file__), "checkpoints"))
    ap.add_argument("--num_train_epochs", type=float, default=100)
    ap.add_argument("--train_split", default="train")
    ap.add_argument("--dev_split", default="dev")
    ap.add_argument(
        "--vocab_dir",
        default=VOCAB_DIR,
        help="Vocab is rebuilt from --train_split each run; must be fold-specific "
        "(not the shared default) when running multiple folds concurrently, or "
        "concurrent writers race on the same vocab.json/phone_map.json.",
    )
    args = ap.parse_args()

    train_rows = load_rows(args.train_split)
    dev_rows = load_rows(args.dev_split)

    pv = PhoneVocab.from_texts([r["ipa_text"] for r in train_rows])
    os.makedirs(args.vocab_dir, exist_ok=True)
    with open(os.path.join(args.vocab_dir, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(pv.to_vocab_json(), f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.vocab_dir, "phone_map.json"), "w", encoding="utf-8") as f:
        json.dump(pv.surrogate_to_phone, f, ensure_ascii=False, indent=2)

    tokenizer = Wav2Vec2CTCTokenizer(
        os.path.join(args.vocab_dir, "vocab.json"),
        unk_token="[UNK]",
        pad_token="[PAD]",
        word_delimiter_token="|",
    )
    feature_extractor = Wav2Vec2FeatureExtractor(
        feature_size=1, sampling_rate=16000, padding_value=0.0, do_normalize=True, return_attention_mask=True
    )
    processor = Wav2Vec2Processor(feature_extractor=feature_extractor, tokenizer=tokenizer)

    model_tag = args.base_model.split("/")[-1]
    out_dir = os.path.join(args.output_dir, model_tag)
    os.makedirs(out_dir, exist_ok=True)
    processor.save_pretrained(out_dir)
    # run_eval_finetuned.py reads phone_map.json from checkpoint_dir, not vocab_dir.
    shutil.copy(os.path.join(args.vocab_dir, "phone_map.json"), os.path.join(out_dir, "phone_map.json"))

    model = Wav2Vec2ForCTC.from_pretrained(
        args.base_model,
        ctc_loss_reduction="mean",
        pad_token_id=processor.tokenizer.pad_token_id,
        vocab_size=len(processor.tokenizer),
        ignore_mismatched_sizes=True,
    )
    model.freeze_feature_encoder()

    train_ds = MonpaPhoneDataset(train_rows, processor, pv)
    dev_ds = MonpaPhoneDataset(dev_rows, processor, pv)
    collator = DataCollatorCTCWithPadding(processor)

    training_args = TrainingArguments(
        output_dir=out_dir,
        group_by_length=True,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=2,
        eval_strategy="steps",
        num_train_epochs=args.num_train_epochs,
        fp16=torch.cuda.is_available(),
        save_steps=10,
        eval_steps=10,
        logging_steps=5,
        learning_rate=3e-4,
        warmup_steps=50,
        weight_decay=0.0,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        data_collator=collator,
        tokenizer=processor.feature_extractor,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=5)],
    )

    trainer.train()
    trainer.save_model(out_dir)
    processor.save_pretrained(out_dir)
    print(f"Saved best checkpoint to {out_dir}")


if __name__ == "__main__":
    main()
