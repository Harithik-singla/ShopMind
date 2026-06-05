# GitHub Workflow Guide for ShopMind

## One-time setup (do this first)

### 1. Create the repo on GitHub
1. Go to github.com → click "New repository"
2. Name it: `shopmind`
3. Set to Public (important for portfolio)
4. Do NOT add README, .gitignore or license — we have our own
5. Click "Create repository"

### 2. Push this project to GitHub
Run these commands from the `shopmind/` folder on your machine,
or use the Colab notebook cells for git commands:

```bash
git init
git add .
git commit -m "initial: project scaffold and Phase 1 data pipeline"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/shopmind.git
git push -u origin main
```

---

## Branch strategy (one branch per phase)

Each phase gets its own branch. This keeps your commit history
clean and shows professional git habits to recruiters.

```bash
# Start Phase 1
git checkout -b phase-1/data-setup

# ... do your work ...

git add .
git commit -m "phase-1: add bitext data loading and intent mapping"
git commit -m "phase-1: add augmented examples for 8 intents"
git commit -m "phase-1: add products.json with 50 items"
git commit -m "phase-1: add distribution chart and validation"

# When phase is done, merge to main
git checkout main
git merge phase-1/data-setup
git push origin main
```

---

## Commit message format

Use this format consistently — it looks professional:

```
<phase>: <what you did>

Examples:
phase-1: add bitext dataset loader with intent mapping
phase-2: fine-tune bert-base-uncased on 15 intents
phase-2: add confusion matrix evaluation script
phase-3: implement bert token classification for NER
phase-4: add dialogue state machine with slot tracking
phase-5: build gradio chat interface with product cards
phase-6: deploy to huggingface spaces
```

---

## What to commit at end of each phase

| Phase | Files to commit |
|---|---|
| Phase 1 | `data/intents.json`, `data/products.json`, `assets/intent_distribution.png` |
| Phase 2 | `models/intent_classifier/config.json`, `assets/confusion_matrix.png`, `assets/loss_curves.png`, `src/train_intent.py` |
| Phase 3 | `models/ner_model/config.json`, `assets/ner_results.png`, `src/train_ner.py` |
| Phase 4 | `src/dialogue_manager.py`, `src/action_executor.py`, `tests/test_dialogue_manager.py` |
| Phase 5 | `app.py`, `src/response_generator.py`, `assets/demo.gif` |
| Phase 6 | Updated `README.md` with full results, live demo URL, architecture diagram |

---

## Update the README progress table after each phase

In README.md, update the Phase Progress table:
- ✅ Complete
- 🔄 In progress
- ⬜ Upcoming

Recruiters visit repos between phases — a live progress table
shows active development and professionalism.

---

## GitHub token for Colab

To push from Colab, use a Personal Access Token (PAT):
1. GitHub → Settings → Developer Settings → Personal Access Tokens → Tokens (classic)
2. Generate new token with `repo` scope
3. In Colab:

```python
import os
os.environ['GITHUB_TOKEN'] = 'your_token_here'  # don't commit this

!git remote set-url origin https://$GITHUB_TOKEN@github.com/YOUR_USERNAME/shopmind.git
!git push origin main
```
