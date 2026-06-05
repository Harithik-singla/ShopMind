# ShopMind 🛍️
### A Conversational E-commerce Assistant powered by NLP

[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange)](https://pytorch.org)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow)](https://huggingface.co)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

> A task-oriented dialogue system that understands user intent, extracts entities, and assists with product discovery, cart management, and order tracking — all through natural conversation.

---

## Demo

> 🚧 Live demo will be added after Phase 5 (HuggingFace Spaces deployment)

---

## Architecture

```
User Input (text)
      ↓
Preprocessing  →  clean, lowercase, tokenize
      ↓
Intent Classifier  →  fine-tuned BERT  →  e.g. search_product
      ↓
Entity Extractor   →  BERT-NER         →  {brand: Nike, price_max: 2000}
      ↓
Dialogue Manager   →  state machine    →  track slots, ask follow-ups
      ↓
Action Executor    →  mock product DB  →  query products.json
      ↓
Response Generator →  templates        →  "Found 3 Nike shoes under ₹2000"
      ↓
Gradio Chat UI
```

---

## Supported Intents (15)

| Category | Intents |
|---|---|
| Discovery | `search_product`, `filter_by_price`, `filter_by_brand`, `filter_by_category` |
| Product | `get_product_details`, `compare_products`, `check_availability` |
| Cart | `add_to_cart`, `remove_from_cart`, `view_cart` |
| Orders | `place_order`, `track_order`, `cancel_order` |
| Support | `return_item`, `get_help` |

---

## Entities Extracted

| Entity | Example |
|---|---|
| `PRODUCT` | "shoes", "iPhone", "kurta" |
| `BRAND` | "Nike", "Samsung", "Fabindia" |
| `PRICE_MAX` | "under ₹2000", "below 500" |
| `PRICE_MIN` | "above ₹1000" |
| `CATEGORY` | "electronics", "clothing" |
| `COLOR` | "red", "black" |
| `SIZE` | "XL", "42" |
| `ORDER_ID` | "#ORD-4521" |

---

## Project Progress

| Phase | Description | Status |
|---|---|---|
| Phase 1 | Data & environment setup | ✅ Complete |
| Phase 2 | Intent classifier (BERT) | 🔄 In progress |
| Phase 3 | NER entity extractor | ⬜ Upcoming |
| Phase 4 | Dialogue state manager | ⬜ Upcoming |
| Phase 5 | Response generator & Gradio UI | ⬜ Upcoming |
| Phase 6 | Deploy & document | ⬜ Upcoming |

---

## Evaluation Results

> Results will be updated as each phase is completed.

### Intent Classifier
| Metric | Score |
|---|---|
| Accuracy | - |
| Macro F1 | - |
| Top confused intents | - |

### NER Model
| Entity | F1 Score |
|---|---|
| PRODUCT | - |
| BRAND | - |
| PRICE | - |

---

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/shopmind.git
cd shopmind
pip install -r requirements.txt
```

### Run on Google Colab
Open `notebooks/phase1_data_setup.ipynb` in Colab and run all cells.

---

## Project Structure

```
shopmind/
├── data/
│   ├── intents.json          # processed intent dataset
│   ├── products.json         # mock product database (50 products)
│   └── raw/                  # raw downloaded datasets
├── models/
│   ├── intent_classifier/    # saved fine-tuned BERT weights
│   └── ner_model/            # saved NER model weights
├── src/
│   ├── data_utils.py         # data loading and preprocessing
│   ├── train_intent.py       # intent classifier training script
│   ├── train_ner.py          # NER model training script
│   ├── dialogue_manager.py   # conversation state machine
│   ├── action_executor.py    # product DB query logic
│   └── response_generator.py # template-based response builder
├── notebooks/
│   ├── phase1_data_setup.ipynb
│   ├── phase2_intent_classifier.ipynb
│   └── phase3_ner_model.ipynb
├── tests/
│   ├── test_intent_classifier.py
│   └── test_dialogue_manager.py
├── app.py                    # Gradio chat interface
├── requirements.txt
└── README.md
```

---

## Tech Stack

- **PyTorch** — model training
- **HuggingFace Transformers** — BERT fine-tuning
- **HuggingFace Datasets** — data loading
- **Gradio** — chat UI and deployment
- **Weights & Biases** — experiment tracking
- **spaCy** — supplementary NLP utilities

---

## License
MIT
