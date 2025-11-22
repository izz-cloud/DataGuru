# Copilot Instructions: Indonesian SMK Sentiment Analysis

## Project Overview
This is a **sentiment classification pipeline** for analyzing student satisfaction surveys at Indonesian vocational schools (SMK). The project predicts whether survey comments are "positif" or "negatif" using machine learning.

### Architecture
- **`train_model.py`**: Builds and serializes ML pipeline (training script, run once to generate artifacts)
- **`preprocessing.py`**: Reusable text preprocessing module (imported by both training and app)
- **`app.py`**: Streamlit web UI for inference (loads pre-trained model and vectorizer)
- **Data**: CSV files with columns `Komentar` (text) and `Sentimen` (label: "positif"/"negatif")

### Data Flow
```
Train CSV → clean_text() → TF-IDF vectorizer → LogisticRegression → 
  model.pkl + tfidf.pkl → Streamlit app → User prediction
```

## Critical Patterns

### Text Preprocessing Pattern
All text must follow this exact 4-step pipeline (see `preprocessing.py` and `train_model.py`):
1. **Lowercase**: `text.lower()`
2. **Remove non-letters**: `re.sub(r'[^a-zA-Z\s]', '', text)` (keeps spaces)
3. **Remove Indonesian stopwords**: Filter against `set(stopwords.words('indonesian'))`
4. **Stem with Sastrawi**: `StemmerFactory().create_stemmer().stem(token)`

⚠️ **Critical**: Both `preprocessing.py` and `train_model.py` define similar functions with identical logic. They must stay in sync. `app.py` imports from `preprocessing.py`.

### Model Serialization
Models are saved to disk as pickle files in the working directory:
- `model.pkl`: Trained LogisticRegression (binary classifier)
- `tfidf.pkl`: Fitted TfidfVectorizer with `max_features=3000`

Both must exist before `app.py` runs (run `train_model.py` first).

## Essential Workflows

### Training the Model
```powershell
python train_model.py
# Generates: model.pkl, tfidf.pkl
# Reads: Survey Kepuasan SMK_Train.csv
```

### Running the Web App
```powershell
streamlit run app.py
# Requires: model.pkl, tfidf.pkl already exist
# Feature: Single-text prediction + bulk CSV analysis
```

### Adding New Features
- **Single prediction**: Text → `preprocess()` → `tfidf.transform()` → `model.predict()`
- **Batch prediction**: Apply `preprocess()` to DataFrame column, then vectorize all rows at once
- **New labels**: Currently binary (positif/negatif); adding more requires retraining full pipeline

## Key Dependencies
- **`nltk`**: English stopwords (but explicitly uses `'indonesian'` corpus)
- **`Sastrawi`**: Indonesian-specific stemming (not generic Porter stemmer)
- **`scikit-learn`**: TF-IDF, LogisticRegression
- **`streamlit`**: Web UI framework
- **`pandas`**: CSV loading and transformation

## Common Gotchas
1. **Column names matter**: `train_model.py` reads `"Komentar"` and `"Sentimen"` columns specifically
2. **Preprocessing order**: Removing non-letters (step 2) must happen before tokenization; order affects stemming
3. **Max features**: TF-IDF uses exactly 3000 features; changing this requires retraining
4. **Indonesian vs English**: Stopwords must be Indonesian; English stopwords will degrade accuracy

## Code Style Notes
- No explicit type hints used (Python 3.6+ compatible)
- Comments are in Indonesian where they exist
- Variable names mix English and Indonesian (e.g., `clean`, `pred`, but `Komentar`)
- Model loading doesn't handle missing files (will crash if pickle files absent)
