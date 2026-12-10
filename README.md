# Urdu news summarization with pretrained transformers (UWJCS Paper ID 210)

Code and outputs for: "Pretrained Transformers for Abstractive Urdu News Summarization:
A Controlled Zero-Shot Comparison and Validity Audit".

## Data
XL-Sum Urdu test split (public): https://huggingface.co/datasets/csebuetnlp/xlsum
The article ids of the 200 main-sample articles are in the `id` column of `mt5_200.csv`.

## Models (used as released, no fine-tuning)
- facebook/bart-base
- csebuetnlp/mT5_multilingual_XLSum
- Imran1/gpt2-urdu-news

## Files
- `notebook_200_articles.ipynb` : Colab notebook that generated the 200-article outputs and BERTScore
- `mt5_200.csv`, `gpt2_200.csv`, `bart_200.csv` : generated summaries (with article id, source, reference)
- `rouge_results_200.csv`, `bertscore_results_200.csv` : scores
- `ablation_only.py`, `ablation_results.csv` : sensitivity analysis (first 100 articles)
- `verify_rouge.py` : Urdu-safe ROUGE implementation and checks used in the paper
- `rerun_models_colab.py` : pilot run (50 articles)

## Settings
BART/mT5: input 512 tokens, 4 beams, no-repeat n-gram 3, max 64 new tokens.
GPT-2: article cut to 400 tokens + Urdu prompt for "summary", greedy decoding, max 60 new tokens.
