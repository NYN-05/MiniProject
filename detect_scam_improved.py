"""Enhanced scam detection with better preprocessing and threshold."""

import os
import sys
import re
import argparse
import pickle
import numpy as np
import torch
import torch.nn as nn

# Import from training script
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_improved_model_pytorch import SimpleTokenizer, EmailClassifier, AttentionLayer

# Constants
NUM_WORDS = 15000
MAX_LENGTH = 300
TOKENIZER_PATH = "tokenizer_pytorch.pkl"
MODEL_PATH = "email_classification_model_pytorch.pth"

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Better threshold - more balanced
IMPROVED_THRESHOLD = 0.5

# Scam indicators for enhanced detection
SCAM_KEYWORDS = {
    'urgent': 3.0,
    'verify': 2.5,
    'suspended': 3.0,
    'click here': 2.5,
    'confirm': 2.0,
    'account': 1.5,
    'password': 2.0,
    'credit card': 3.0,
    'social security': 3.5,
    'ssn': 3.5,
    'bank': 2.0,
    'paypal': 2.0,
    'immediately': 2.5,
    'expire': 2.5,
    'winner': 3.0,
    'congratulations': 2.5,
    'prize': 3.0,
    'claim': 2.5,
    'refund': 2.0,
    'tax': 2.0,
    'irs': 3.0,
    'fbi': 3.5,
    'police': 2.5,
    'legal action': 3.0,
    'arrest': 3.5,
}

URL_PATTERNS = [
    # Suspicious URL patterns with protocol (excluding trusted domains)
    r'http[s]?://(?!(?:www\.)?(?:google|microsoft|apple|amazon|facebook|github|linkedin|twitter|instagram|youtube|wikipedia|gmail|outlook|yahoo|office365|teams)\.com)',
    
    # URL shorteners (high risk)
    r'bit\.ly',
    r'tinyurl',
    r'goo\.gl',
    r'ow\.ly',
    r't\.co',
    r'buff\.ly',
    r'adf\.ly',
    r'short\.link',
    r'rb\.gy',
    r'cutt\.ly',
    r'is\.gd',
    r'clicky\.me',
    r'bl\.ink',
    
    # Typosquatting patterns (common misspellings)
    r'paypa1',  # paypal with 1 instead of l
    r'amaz0n',  # amazon with 0 instead of o
    r'micros0ft',  # microsoft typo
    r'g00gle',  # google with zeros
    r'facebbok',
    r'bankofameric',
    r'wellsfarg0',
    r'app1e',
    
    # Suspicious TLDs (commonly used in phishing)
    r'\.xyz\b',
    r'\.top\b',
    r'\.gq\b',
    r'\.ml\b',
    r'\.cf\b',
    r'\.tk\b',
    r'\.pw\b',
    r'\.cc\b',
    r'\.info\b(?!.*@)',  # .info but not in email
    r'\.click\b',
    r'\.link\b',
    r'\.loan\b',
    r'\.win\b',
    r'\.download\b',
    
    # Suspicious subdomain patterns
    r'secure-[^\s]+\.(?!(?:google|microsoft|apple|amazon)\.com)',
    r'verify-[^\s]+',
    r'account-[^\s]+',
    r'update-[^\s]+',
    r'confirm-[^\s]+',
    r'login-[^\s]+',
    
    # IP addresses in URLs (very suspicious)
    r'http[s]?://\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}',
    r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}(?:/|:)',
    # Suspicious TLDs (with or without protocol)
    r'(?:http[s]?://|www\.)[a-z0-9-]+\.(?:xyz|top|tk|ml|ga|cf|gq|work|click|link|icu|bid|online|site|info)',
    # Misspelled domains
    r'paypa[l1]',
    r'g[o0][o0]gle',
    r'micr[o0]s[o0]ft',
    r'amaz[o0]n',
    r'bank.*of.*america',
    r'wells.*farg[o0]',
    r'chase.*(?!\.com)',
    # Phishing action patterns
    r'verify.*(?:account|identity|payment|information)',
    r'update.*(?:payment|billing|account|information)',
    r'confirm.*(?:identity|account|payment)',
    r'secure.*(?:login|account|access)',
    r'suspended.*(?:account|access)',
]


def extract_features(text):
    """Extract additional scam indicators from text."""
    text_lower = text.lower()
    features = {}
    
    # Count scam keywords
    keyword_score = 0
    for keyword, weight in SCAM_KEYWORDS.items():
        if keyword in text_lower:
            keyword_score += weight
    features['keyword_score'] = min(keyword_score / 10.0, 1.0)  # Normalize
    
    # Enhanced URL detection
    url_score = 0
    
    # Check for URL patterns
    for pattern in URL_PATTERNS:
        matches = re.findall(pattern, text_lower, re.IGNORECASE)
        url_score += len(matches) * 0.4
    
    # Check for "click here" or "click link" patterns
    click_patterns = [r'click\s+here', r'click\s+this', r'click\s+link', r'click\s+below']
    for pattern in click_patterns:
        if re.search(pattern, text_lower):
            url_score += 0.5
    
    # Check for URL-like strings without protocol
    if re.search(r'www\.[a-z0-9-]+\.', text_lower):
        url_score += 0.3
    
    # Check for suspicious link text
    if re.search(r'(verify|confirm|secure|update).*link', text_lower):
        url_score += 0.6
    
    features['url_score'] = min(url_score, 1.0)
    
    # Check for urgency (multiple exclamation marks, caps)
    caps_ratio = sum(1 for c in text if c.isupper()) / max(len(text), 1)
    exclamation_count = text.count('!')
    features['urgency_score'] = min((caps_ratio * 2 + exclamation_count * 0.1), 1.0)
    
    # Check for requests for personal info
    personal_info_patterns = [
        r'social security',
        r'\bssn\b',
        r'credit card',
        r'password',
        r'pin\b',
        r'account number',
    ]
    personal_info_score = sum(1 for p in personal_info_patterns if re.search(p, text_lower))
    features['personal_info_score'] = min(personal_info_score / 3.0, 1.0)
    
    return features


def load_model_and_tokenizer():
    """Load PyTorch model and tokenizer."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    
    if not os.path.exists(TOKENIZER_PATH):
        raise FileNotFoundError(f"Tokenizer not found: {TOKENIZER_PATH}")
    
    # Import for pickle compatibility
    import importlib
    try:
        train_module = importlib.import_module('train_improved_model_pytorch')
        globals()['SimpleTokenizer'] = train_module.SimpleTokenizer
    except ImportError:
        pass
    
    # Load tokenizer
    with open(TOKENIZER_PATH, 'rb') as f:
        tokenizer = pickle.load(f)
    
    # Load model
    model = EmailClassifier(
        vocab_size=NUM_WORDS + 1,
        embedding_dim=128,
        lstm_units=128,
        max_length=MAX_LENGTH
    ).to(device)
    
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model, tokenizer


def preprocess_email(text):
    """Preprocess email text."""
    if not text:
        return ""
    
    text = str(text).lower()
    text = re.sub(r'http[s]?://\S+', ' urllink ', text)
    text = re.sub(r'www\.\S+', ' urllink ', text)
    text = re.sub(r'\S+@\S+', ' emailaddr ', text)
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'[^a-z0-9\s\.\!\?]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    
    return text.strip()


def predict_improved(text, threshold=None, model=None, tokenizer=None):
    """Enhanced prediction with feature engineering."""
    if model is None or tokenizer is None:
        model, tokenizer = load_model_and_tokenizer()
    
    if threshold is None:
        threshold = IMPROVED_THRESHOLD
    
    # Extract additional features
    features = extract_features(text)
    
    # Get model prediction
    processed_text = preprocess_email(text)
    words = processed_text.split()
    
    # Tokenize
    seq = tokenizer.texts_to_sequences([processed_text])[0]
    
    # Pad
    if len(seq) < MAX_LENGTH:
        seq = seq + [0] * (MAX_LENGTH - len(seq))
    else:
        seq = seq[:MAX_LENGTH]
    
    # Predict
    model.eval()
    with torch.no_grad():
        seq_tensor = torch.tensor([seq], dtype=torch.long).to(device)
        output = model(seq_tensor)
        model_score = output.item()
    
    # Combine model score with features (increased URL weight)
    feature_boost = (
        features['keyword_score'] * 0.25 +
        features['url_score'] * 0.35 +
        features['urgency_score'] * 0.15 +
        features['personal_info_score'] * 0.3
    )
    
    # Enhanced score
    final_score = min(model_score + feature_boost, 1.0)
    
    # Determine label
    label = 'SCAM' if final_score >= threshold else 'NOT SCAM'
    confidence = final_score if final_score >= threshold else (1 - final_score)
    
    return {
        'label': label,
        'final_score': final_score,
        'model_score': model_score,
        'feature_boost': feature_boost,
        'threshold': threshold,
        'confidence': confidence,
        'features': features,
        'explanation': _generate_explanation(label, features, final_score)
    }


def _generate_explanation(label, features, score):
    """Generate human-readable explanation for non-technical users."""
    simple_explanation = ""
    warning_signs = []
    
    if label == 'SCAM':
        simple_explanation = "⚠️ This email appears to be a SCAM. "
        
        if features['keyword_score'] > 0.3:
            warning_signs.append(f"Uses suspicious words like: {', '.join(features.get('found_keywords', ['urgent', 'verify'])[:3])}")
        
        if features['url_score'] > 0.3:
            urls = features.get('suspicious_urls', [])
            if urls:
                warning_signs.append(f"Contains suspicious links: {urls[0]}...")
            else:
                warning_signs.append("Contains suspicious or shortened links")
        
        if features['urgency_score'] > 0.3:
            warning_signs.append("Tries to pressure you with urgency (CAPITAL LETTERS, multiple !!!)")
        
        if features['personal_info_score'] > 0.3:
            warning_signs.append("Asks for personal information (passwords, credit cards, SSN)")
        
        if score > 0.9:
            simple_explanation += "This is almost certainly a scam attempt."
        elif score > 0.7:
            simple_explanation += "This has strong indicators of being a scam."
        else:
            simple_explanation += "This shows signs of being a scam."
    else:
        simple_explanation = "✅ This email appears to be LEGITIMATE. "
        if score < 0.2:
            simple_explanation += "No suspicious patterns detected."
        else:
            simple_explanation += "Some caution advised, but likely safe."
    
    if warning_signs:
        return simple_explanation + " Warning signs: " + " • ".join(warning_signs)
    return simple_explanation


def main():
    parser = argparse.ArgumentParser(description='Enhanced scam email detection')
    parser.add_argument('--text', type=str, help='Email text to analyze')
    parser.add_argument('--file', type=str, help='Path to file containing email text')
    parser.add_argument('--threshold', type=float, default=IMPROVED_THRESHOLD,
                       help=f'Decision threshold (default: {IMPROVED_THRESHOLD})')
    
    args = parser.parse_args()
    
    # Get input text
    if args.text:
        text = args.text
    elif args.file:
        with open(args.file, 'r', encoding='utf-8') as f:
            text = f.read()
    else:
        print("Error: No input provided. Use --text or --file")
        sys.exit(1)
    
    # Predict
    result = predict_improved(text, threshold=args.threshold)
    
    # Print results
    print(f"\n{'='*60}")
    print(f"RESULT: {result['label']}")
    print(f"{'='*60}")
    print(f"Final Score:     {result['final_score']:.4f}")
    print(f"Model Score:     {result['model_score']:.4f}")
    print(f"Feature Boost:   {result['feature_boost']:.4f}")
    print(f"Threshold:       {result['threshold']:.4f}")
    print(f"Confidence:      {result['confidence']*100:.1f}%")
    print(f"\nFeature Scores:")
    print(f"  - Keywords:    {result['features']['keyword_score']:.4f}")
    print(f"  - URLs:        {result['features']['url_score']:.4f}")
    print(f"  - Urgency:     {result['features']['urgency_score']:.4f}")
    print(f"  - Personal Info: {result['features']['personal_info_score']:.4f}")
    print(f"\nExplanation: {result['explanation']}")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
