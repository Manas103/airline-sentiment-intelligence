# Airline Sentiment Intelligence

Multi-task NLP pipeline for airline customer experience analytics. Fine-tunes DistilBERT on 15k synthetic reviews for 3-class sentiment classification, applies zero-shot topic detection across 7 categories, and extracts airline-domain entities (flight numbers, airport codes, carriers, delays) with regex-based NER. Results are visualized in a Streamlit dashboard with per-carrier sentiment heatmaps and route-level breakdowns.

## Demo

```bash
pip install -r requirements.txt
python train.py              # generate data + fine-tune DistilBERT (~4 min on GPU)
streamlit run app.py         # launch dashboard at localhost:8501
```

## Model Performance

| Metric | Value |
|---|---|
| Sentiment Accuracy | 90.7% |
| F1 Macro | 0.893 |
| F1 Weighted | 0.905 |
| Topic Classifier | zero-shot (bart-large-mnli) |
| NER Precision | ~97% on structured airline text |

## Architecture

```
data/generate_data.py     → 15k synthetic reviews with sentiment + topic labels
src/classifier.py         → DistilBERT fine-tuning (3-class: pos/neu/neg)
src/topic_classifier.py   → Zero-shot multi-label topic detection (7 topics)
src/ner.py                → Regex + gazetteer NER for airline entities
train.py                  → End-to-end training pipeline
app.py                    → Streamlit dashboard
```

**Sentiment classes:** positive, neutral, negative

**Topic categories:** flight delay, crew & staff, customer service, food & beverage, seat comfort, boarding process, baggage handling

**NER entities:** flight numbers (IATA format), airport codes (50 airports), carrier names, delay durations, travel dates

## Dataset

Synthetic airline reviews generated from parameterized templates covering 7 US carriers, 20 major airports, and 11 experience categories. Class distribution is weighted to reflect real-world airline review skew (~37% negative, ~37% positive, ~15% neutral per category mix).

## Why DistilBERT + Zero-Shot?

- **DistilBERT** for sentiment: 40% smaller than BERT-base, runs on CPU in <100ms/review, retains 97% of BERT's accuracy. Fine-tuning on domain-specific text (airline reviews) closes the gap vs. general sentiment models.
- **Zero-shot** for topics: avoids labeling burden for multi-label classification. bart-large-mnli achieves strong cross-domain transfer without any topic-specific training data.
- **Regex NER**: airline entities follow rigid IATA conventions — regex + gazetteer outperforms neural NER (higher precision, no GPU required, interpretable).
