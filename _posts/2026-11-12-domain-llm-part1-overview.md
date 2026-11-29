---
layout: post
title: "Continued Pretraining vs SFT for a Domain LLM (Part 1: CPT on Qwen3-4B)"
description: "Continued pretraining (CPT) vs supervised fine-tuning (SFT) for a domain LLM: what CPT is for, a failed overnight Qwen3-4B LoRA run on classic chapters, and the corpus → Trainer path to rebuild."
keywords: "continued pretraining, CPT vs SFT, domain LLM, LoRA, supervised fine-tuning, Qwen3-4B, PEFT, Runpod, classic literature, BetterReads"
date: 2026-11-12
comments: true
series: domain-llm
part: 1
sitemap: true
tags:
  - LLM
  - LoRA
  - Fine-tuning
  - CPT
  - PyTorch
  - Hugging Face
  - series
glossary:
  - Continued Pretraining
  - LoRA
  - Supervised Fine-Tuning
  - PEFT
  - Causal Language Model
  - RAG
  - Chat Template
  - Next-Token Prediction
  - Pretraining
---

**Continued pretraining (CPT)** and **supervised fine-tuning (SFT)** are easy to mix up when you want a small open model that knows *your* domain. CPT keeps the next-token objective on unlabeled domain text so names, phrasing, and local sequences land in the weights (often a [LoRA](/ai-glossary/lora/) adapter). SFT is a later, labeled stage: chat or QA pairs teach answer format, not a substitute for the domain corpus. Terms: [CPT](/ai-glossary/continued-pretraining/), [SFT](/ai-glossary/supervised-fine-tuning/), [causal language model](/ai-glossary/causal-language-model/).

I learned that the hard way on [BetterReads](https://www.betterreads.dev), the reading system I build for serious classics reading (book in a real reader, companions beside the text, not another ChatPDF wrapper). On guide pages people ask plot questions such as:

> Why did Heathcliff marry Isabella?

Anyone can say the wife's name. Why he married her takes reading the book. It is not love. In [*Wuthering Heights*](https://betterreads.dev/reader?bookId=wuthering_heights_se&preview=1&q=wuthering&utm_source=blog) he marries her to get back at Catherine and closer to the Linton house. Hosted models can explain that. The hard part is cost: every Ask call to an API grows with traffic. I want BR-Classics-Chat as our own small model on our chapter corpus, with DeepSeek as fallback.

So I tried specializing `Qwen/Qwen3-4B-Instruct-2507` myself: CPT on chapter JSONL, then a light format SFT. I ran that stack overnight on Runpod. The adapter was bad. I did **not** put it in production. This series is the field note: what CPT is supposed to do, what I trained, why the smoke looked wrong, and the code path I will rebuild. Full glossary: [AI Glossary](/ai-glossary/).

I am not training a frontier model from random weights. First-stage [pretraining](/ai-glossary/pretraining/) ([next-token prediction](/ai-glossary/next-token-prediction/) on a huge corpus) already happened for Qwen. Domain work is a *later* CPT stage on *our* chapters, same objective. Teaching reply format is a separate SFT step (Part 2). Mixing those two stages is part of why the first attempt shipped nothing useful.

### CPT vs SFT for BetterReads Ask

BetterReads Ask is plot and character questions next to the book, not open chat. Two stages do different jobs:

| Stage | Data | What it is for on BR | Ask example |
| --- | --- | --- | --- |
| **CPT** | Unlabeled chapter text (JSONL) | Put edition names and plot-local sequences into the weights | "Who did Heathcliff marry?" needs **Isabella Linton**, not Lintop / Earnshaw. "Why did Heathcliff marry Isabella?" needs the revenge / Linton-house motive from the chapters, not a love story. |
| **SFT** | Labeled user/assistant pairs | Teach short, grounded reply format under the chat template | Same question, but the model should answer in one or two sentences, stay on the book, and not ramble like a generic chatbot. SFT does not teach who Isabella is. |
| **RAG** (serve time) | Retrieved chapter passages | Point the model at the right page when answering | Fetch the marriage / Isabella chapters for that Ask turn. No weight update. |

Concrete split for this product:

- **Need CPT** when the base model already "knows" *Wuthering Heights* from the web but still invents surnames, blends editions, or gives the wrong motive on BR gold prompts. That is a domain-sequence problem. SFT on a few dozen QA rows will not fix it.
- **Need SFT** after CPT (or on a base that is already factually good enough) when answers are correct but wrong format: too long, off-template, or chatty instead of a short Ask reply.
- **Skip CPT** only if base + retrieval already beat your Ask eval on names and motives and you only need format. For BR-Classics-Chat cost targets that was not true enough, so I ran CPT first.

## Series map

| Part | Topic | Status |
| --- | --- | --- |
| **1** | Overview + CPT (failed BetterReads overnight run + code path) | **this post** |
| **2** | Light format SFT (reply format, not facts) | planned |
| **3** | Renting a GPU, durable adapters, cost | planned |
| **4** | Eval smoke tests vs base model | planned |

## CPT in the training stack

Think in the same order you would build an LLM from scratch, then stop before the instruction-tuning chapter:

1. **Unlabeled next-token training** builds (or, here, *continues*) language modeling on raw documents. No user/assistant roles. Loss is $-\log p$ of the true next token. For BetterReads that corpus is chapter JSONL from our EPUB pipeline.
2. **Instruction / format fine-tuning** comes *after*. Small chat or QA sets teach how replies should look (length, template, grounding). They do not replace the library in the weights.
3. **[Retrieval](/ai-glossary/rag/) at serve time** is separate again: look up the right passage when answering.

The intended BetterReads stack (what I am trying to get right):

1. Start from an [instruct](/ai-glossary/instruct-model/) open model (`Qwen/Qwen3-4B-Instruct-2507`).
2. Run **CPT** on classic chapter text so names, phrasing, and plot-local sequences land in a [LoRA](/ai-glossary/lora/) adapter.
3. Run a **short format [SFT](/ai-glossary/supervised-fine-tuning/)** on top (Part 2). Retrieval when serving.

```mermaid
flowchart LR
  A[Qwen3-4B Instruct] --> B[CPT on BetterReads chapters]
  B --> C[Light format SFT]
  C --> D[Serve + optional retrieval]
```

## What I actually ran

Local MPS smokes live in `betterreads-rag` (`scripts/train_br_classics_local.py`). The real epoch ran on a **Runpod** CUDA box with a network volume at `/workspace`, driven by `scripts/runpod_br_classics_train.sh`.

| Item | Value |
| --- | --- |
| Product | BetterReads BR-Classics-Chat |
| Base | `Qwen/Qwen3-4B-Instruct-2507` |
| Corpus | `classics_cpt_all.jsonl`, **76,187** chapter-sized rows |
| CPT steps | **9,524** (~1 epoch at batch 1, grad accum 8) |
| LoRA | full attn + MLP, `r=16`, ~33M trainable / 4.06B total |
| Seq length | 1024 |
| Where | Runpod CUDA pod, adapters on the network volume |
| CPT wall time | **~14.1 hours** (`train_runtime` ≈ 5.08×10⁴ s); overnight |
| CPT loss | ~3.18 early → ~2.33 near the end; mean train loss ≈ 2.60 |
| Finished | 2026-10-12, `DONE 2026-10-12T21:09:13Z` |

The same overnight job chained a short format SFT (200 steps on 139 chat rows, ~6 minutes) and a smoke generate. I treat SFT as Part 2 in this series so I stop collapsing domain CPT and format SFT into one vague fine-tune. The CPT fact stands: the full classic corpus saw one real CUDA epoch, not a laptop toy run. That still was not enough quality to use.

Smoke prompt after the chained adapters:

> Who did Heathcliff marry in Wuthering Heights?

Model output:

> Heathcliff married Isabella Lintop, the daughter of the Earnshaw family.

Target answer: **Isabella Linton** (Linton household, not Earnshaw). Wrong surname, wrong family, confident tone. Other probes were worse: fluent nonsense, blended editions, answers that sounded literary and were still false. I shelved the adapters. Loss going from ~3.2 to ~2.3 does not mean the product got a specialist.

## What not to do

**Do not expect SFT alone to inject a library.** Fine-tuning only on Q&A pairs mostly teaches answer *style*. The model will still invent plot points and blend editions. I have made that mistake: clean chat, confident wrong facts.

**Do not treat a laptop smoke test as a domain train.** A few hundred documents, tiny LoRA, short context, and a few dozen steps prove that the *code* runs. They do not prove the corpus landed in the weights. Before the overnight Runpod job, I had already seen local "trains" that left Heathcliff facts untouched.

**Do not confuse "I have a corpus file" with "I trained on it."** Seventy-six thousand rows on disk mean nothing if the job only sees the first few hundred and stops early. The BetterReads CPT job set `max_steps` from `ceil(n_rows / grad_accum)` so one epoch meant one epoch.

## Laptop vs cloud

| Knob | Laptop smoke | BetterReads CPT (Runpod) |
| --- | --- | --- |
| LoRA targets | `q_proj`, `v_proj` | attn + MLP |
| Rank | 8 | 16 |
| Sequence length | 512 | 1024 |
| Steps | tens / capped | 9,524 (~1 epoch) |
| Device | MPS / small GPU | rented CUDA |

On Apple silicon, a serious LoRA config at long context can cost on the order of **minutes per optimizer step**. That is how a "quick 100-step job" turns into a multi-day fantasy. I shrink the job for local CI and rent a GPU for the epoch.

## Cost intuition

For ~76k chapter-sized samples on a mid-tier cloud GPU, one CPT overnight is often **tens of dollars**, not hundreds, if I stop the pod when training finishes. Part 3 will cover volumes, SSH upload, and not leaving the meter running.

## How I judge success (and why this run failed)

For a next attempt I will keep a fixed prompt set (BetterReads gold archetypes such as who-married / who-is-X) and ask the same way to:

1. Base model (no adapter)
2. CPT-only adapter
3. CPT + format SFT adapter
4. Optional: adapter + retrieved passages

Heathcliff / Isabella is the canary. On this run the canary failed hard enough that I never hosted the LoRA. A usable specialist has to beat the base model on those prompts *and* stay safe out of domain. Fluency alone is not a pass. Part 4 will turn that into a real eval loop before I burn another overnight.

---

The rest of this post is the CPT code path I use locally and on the pod: corpus → dataset → LoRA → `Trainer`.

## Corpus format

[Continued pretraining](/ai-glossary/continued-pretraining/) is ordinary [causal language modeling](/ai-glossary/causal-language-model/) on raw domain text. Same objective as first-stage [pretraining](/ai-glossary/pretraining/), different corpus and starting weights. No [chat template](/ai-glossary/chat-template/). No "assistant:" lines. Just [next-token prediction](/ai-glossary/next-token-prediction/) over BetterReads chapters so the instruct model absorbs that domain before Part 2 teaches reply format.

One JSON object per line. The trainer only needs `text`; I keep ids for debugging.

```json
{"text": "Title: Chapter I\nBook-id: wuthering_heights\n\n1801. I have just returned from a visit to my landlord…", "book_id": "wuthering_heights", "chapter_id": "ch01"}
```

Build it from whatever chapter files you already have:

```python
import json
from pathlib import Path

def write_cpt_jsonl(
    chapters: list[dict],
    out_path: Path,
    max_chars: int = 12_000,
) -> int:
    """chapters: [{book_id, chapter_id, title, text}, ...]"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out_path.open("w", encoding="utf-8") as out:
        for ch in chapters:
            body = (ch.get("text") or "").strip()
            if len(body) < 80:
                continue
            body = body[:max_chars]
            header = (
                f"Title: {ch.get('title', '').strip()}\n"
                f"Chapter-id: {ch.get('chapter_id', '')}\n"
                f"Book-id: {ch.get('book_id', '')}\n\n"
            )
            row = {
                "text": header + body,
                "book_id": ch.get("book_id"),
                "chapter_id": ch.get("chapter_id"),
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n
```

Why a short header? It gives the model light provenance inside the stream without turning CPT into instruction tuning.

I skip license pages and empty stubs. I prefer **chapter-sized** units over whole novels in one sample so truncation is predictable.

## Load texts for CPT (not chat)

```python
import json
from pathlib import Path

def load_cpt_texts(path: Path) -> list[str]:
    texts = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            t = (row.get("text") or "").strip()
            if t:
                texts.append(t)
    if not texts:
        raise SystemExit(f"No texts in {path}")
    return texts
```

Contrast with SFT later: SFT rows use `messages` and `tokenizer.apply_chat_template(...)`. CPT must **not** wrap chapters in fake user/assistant turns.

## Minimal causal-LM dataset

Labels equal input ids: the standard LM objective. This avoids a `datasets` / pyarrow dependency when I want a thin script:

```python
class TextDataset:
    def __init__(self, texts: list[str], tokenizer, max_length: int = 1024):
        self.rows = []
        for text in texts:
            enc = tokenizer(
                text,
                truncation=True,
                max_length=max_length,
                padding=False,
            )
            ids = enc["input_ids"]
            self.rows.append(
                {
                    "input_ids": ids,
                    "attention_mask": enc.get("attention_mask")
                    or [1] * len(ids),
                    "labels": list(ids),
                }
            )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        return self.rows[idx]
```

**Caveat:** tokenizing everything up front is simple and memory-hungry. Fine for tens of thousands of chapters on a training box; for millions of docs, stream or cache Arrow shards instead.

## Attach LoRA

```python
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

def load_for_cpt(
    base: str,
    device: str,
    *,
    full_lora: bool = True,
    lora_r: int = 16,
):
    tokenizer = AutoTokenizer.from_pretrained(base, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.float16 if device in {"cuda", "mps"} else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        base,
        dtype=dtype,
        low_cpu_mem_usage=True,
        device_map="auto" if device == "cuda" else None,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    targets = (
        ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        if full_lora
        else ["q_proj", "v_proj"]  # laptop smoke
    )
    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=targets,
    )
    model = get_peft_model(model, peft_config)
    if device != "cuda":
        model.to(device)
    model.print_trainable_parameters()
    return model, tokenizer
```

Rule of thumb:

- **Smoke (MPS):** `full_lora=False`, `r=8`, `max_length=512`, few dozen steps.
- **Real CPT (CUDA):** `full_lora=True`, `r=16`, `max_length=1024+`, ~one epoch.

## Train with Hugging Face `Trainer`

```python
from transformers import DataCollatorForLanguageModeling, Trainer, TrainingArguments

def train_cpt(
    model,
    tokenizer,
    dataset: TextDataset,
    output_dir: str,
    *,
    max_steps: int,
    batch_size: int = 1,
    grad_accum: int = 8,
    lr: float = 2e-4,
    device: str = "cuda",
):
    args = TrainingArguments(
        output_dir=output_dir,
        max_steps=max_steps,
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        logging_steps=10,
        save_steps=max(max_steps // 4, 1),
        save_total_limit=2,
        fp16=(device == "cuda"),
        bf16=False,
        dataloader_pin_memory=False,
        dataloader_num_workers=0,
        report_to=[],
        remove_unused_columns=False,
        optim="adamw_torch",
        gradient_checkpointing=True,
        max_grad_norm=1.0,
    )
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset,
        data_collator=collator,
    )
    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
```

Step count for roughly one epoch:

```python
n_rows = len(dataset)
grad_accum = 8
max_steps = (n_rows + grad_accum - 1) // grad_accum
```

With `batch_size=1` and `grad_accum=8`, each optimizer step sees eight micro-batches.

## Glue it together

```python
def main():
    device = "cuda" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    base = "Qwen/Qwen3-4B-Instruct-2507"  # or a local checkout
    texts = load_cpt_texts(Path("data/domain_cpt.jsonl"))
    # optional smoke: texts = texts[:400]

    model, tokenizer = load_for_cpt(
        base, device, full_lora=(device == "cuda"), lora_r=16 if device == "cuda" else 8
    )
    max_len = 1024 if device == "cuda" else 512
    ds = TextDataset(texts, tokenizer, max_length=max_len)

    grad_accum = 8 if device == "cuda" else 2
    steps = (len(ds) + grad_accum - 1) // grad_accum
    if device != "cuda":
        steps = min(steps, 40)  # smoke only

    train_cpt(
        model,
        tokenizer,
        ds,
        output_dir="out/cpt-lora",
        max_steps=steps,
        grad_accum=grad_accum,
        device=device,
    )

if __name__ == "__main__":
    main()
```

Dependencies:

```bash
pip install "transformers>=4.51" peft accelerate sentencepiece
```

## What "done" is not

After the overnight BetterReads CPT pass, the adapter produced fluent classic-flavored text. That fooled me briefly. Fluency is cheap. Correct named entities and edition-faithful answers are not. The chained format SFT improved reply format without fixing the facts. I did not deploy `br-classics-cpt-lora` / `br-classics-sft-lora`.

If I run this again, "done" for CPT alone means: fixed factual prompts move relative to the base model in a logged eval, not a single smoke string and a falling train loss. Checklist items below are necessary, not sufficient.

## Checklist

- [ ] JSONL is raw `text`, not chat `messages`
- [ ] Front matter / junk filtered
- [ ] `labels == input_ids` (causal LM)
- [ ] LoRA capacity matches ambition (modules + rank + seq len)
- [ ] Step count ≈ full corpus / effective batch, not "40 steps forever"
- [ ] Adapter saved to durable disk (Runpod network volume) before I kill the machine
- [ ] Base vs adapter eval on gold prompts *before* any product hookup
- [ ] Do not ship on fluency alone

## Next

Part 2 walks through format SFT as its own stage: how the chat rows are structured, why a 200-step pass on 139 rows cannot rescue a weak CPT, and how I want to resume a CPT adapter without pretending SFT injects the library. The point of the series is to understand CPT and SFT well enough that the next BetterReads overnight run is worth hosting.
