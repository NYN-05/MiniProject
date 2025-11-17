"""Improved Flask web app with enhanced detection."""

from flask import Flask, render_template, request
import os
import sys

# Import SimpleTokenizer from training script
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_improved_model_pytorch import SimpleTokenizer

from detect_scam_improved import predict_improved, load_model_and_tokenizer, IMPROVED_THRESHOLD

app = Flask(__name__)

# Initialize as None, will load on first request
MODEL_OBJ = None
TOKENIZER_OBJ = None


def get_model_and_tokenizer():
    """Load model and tokenizer (cached)."""
    global MODEL_OBJ, TOKENIZER_OBJ
    
    if MODEL_OBJ is None or TOKENIZER_OBJ is None:
        MODEL_OBJ, TOKENIZER_OBJ = load_model_and_tokenizer()
        print("Loaded model and tokenizer")
    
    return MODEL_OBJ, TOKENIZER_OBJ


@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    email_text = ''
    threshold = IMPROVED_THRESHOLD

    if request.method == 'POST':
        email_text = request.form.get('email', '')
        try:
            thr_val = request.form.get('threshold', '')
            if thr_val and thr_val.strip():
                threshold = float(thr_val)
        except ValueError:
            threshold = IMPROVED_THRESHOLD

        if not email_text.strip():
            result = {'error': 'No email text provided.'}
        else:
            try:
                model, tokenizer = get_model_and_tokenizer()
                result = predict_improved(
                    text=email_text,
                    threshold=threshold,
                    model=model,
                    tokenizer=tokenizer
                )
            except Exception as e:
                result = {'error': f'Error: {str(e)}'}

    return render_template('index_improved.html', result=result, email_text=email_text, threshold=threshold)


if __name__ == '__main__':
    print("\n" + "="*60)
    print("IMPROVED EMAIL SCAM DETECTOR")
    print("="*60)
    print(f"Enhanced with:")
    print("  ✓ Better threshold ({IMPROVED_THRESHOLD})")
    print("  ✓ Feature engineering (keywords, URLs, urgency)")
    print("  ✓ Detailed explanations")
    print("  ✓ Confidence scores")
    print("="*60 + "\n")
    app.run(host='0.0.0.0', port=5001, debug=True)
