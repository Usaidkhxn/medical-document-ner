# DocuMedNER: Medical Document Entity Extraction (NER) with Long-Context Chunking

DocuMedNER fine-tunes a transformer model for medical named entity recognition (NER) and adds long-context chunking (stride overlap) to handle long, multi-section documents.

## Why this project
Healthcare and administrative documents are messy: entities are ambiguous, formatting varies, and ground truth can be incomplete. This project focuses on building a reliable extraction pipeline with evaluation + error analysis.

## What it does
- Fine-tunes a transformer-based token classification model (PyTorch + HuggingFace)
- Extracts text from multi-passage documents (BigBio KB format)
- Long-context chunking with overlap using `max_length` + `stride`
- Computes token/entity-level metrics (precision/recall/F1) using `seqeval`
- Saves model artifacts + evaluation metrics

## Dataset
- BigBio / BC5CDR (CHEMICAL + DISEASE entities)

## Setup
```bash
pip install -r requirements.txt

```


