"""Train an improved email scam detection model with PyTorch.

Improvements:
- Larger sequence length (300 tokens)
- Bidirectional LSTM with attention mechanism
- Better text preprocessing (combine Subject+Body, clean thoroughly)
- Class weighting for imbalanced data
- Stratified train/val/test split
- Early stopping and learning rate reduction
- Dropout and L2 regularization
- Save best model + tokenizer
"""
import os
import re
import pickle
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import json

# Configuration
MAX_LENGTH = 300
NUM_WORDS = 15000
EMBEDDING_DIM = 128
LSTM_UNITS = 128
EPOCHS = 20
BATCH_SIZE = 64
VALIDATION_SPLIT = 0.15
TEST_SPLIT = 0.15
LEARNING_RATE = 0.001

CSV_PATH = 'enron_data_fraud_labeled.csv'
TOKENIZER_PATH = 'tokenizer_pytorch.pkl'
MODEL_PATH = 'email_classification_model_pytorch.pth'
VOCAB_PATH = 'vocab_pytorch.json'

# Set random seeds
np.random.seed(42)
torch.manual_seed(42)

# Check device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


class SimpleTokenizer:
    """Simple word tokenizer for text processing."""
    
    def __init__(self, num_words=15000, oov_token='<OOV>'):
        self.num_words = num_words
        self.oov_token = oov_token
        self.word_index = {oov_token: 1}  # Reserve 0 for padding
        self.index_word = {1: oov_token}
        
    def fit_on_texts(self, texts):
        """Build vocabulary from texts."""
        word_counts = Counter()
        for text in texts:
            words = text.lower().split()
            word_counts.update(words)
        
        # Get most common words
        most_common = word_counts.most_common(self.num_words - 1)
        
        # Build word_index (1-based, 0 reserved for padding)
        for idx, (word, _) in enumerate(most_common, start=2):
            self.word_index[word] = idx
            self.index_word[idx] = word
    
    def texts_to_sequences(self, texts):
        """Convert texts to sequences of integers."""
        sequences = []
        oov_idx = self.word_index[self.oov_token]
        
        for text in texts:
            words = text.lower().split()
            seq = [self.word_index.get(word, oov_idx) for word in words]
            sequences.append(seq)
        
        return sequences
    
    def to_json(self):
        """Save tokenizer config as JSON."""
        return json.dumps({
            'num_words': self.num_words,
            'oov_token': self.oov_token,
            'word_index': self.word_index,
            'index_word': {int(k): v for k, v in self.index_word.items()}
        })
    
    @classmethod
    def from_json(cls, json_string):
        """Load tokenizer from JSON."""
        config = json.loads(json_string)
        tokenizer = cls(num_words=config['num_words'], oov_token=config['oov_token'])
        tokenizer.word_index = config['word_index']
        tokenizer.index_word = {int(k): v for k, v in config['index_word'].items()}
        return tokenizer


class EmailDataset(Dataset):
    """PyTorch Dataset for email classification."""
    
    def __init__(self, sequences, labels, max_length):
        self.sequences = sequences
        self.labels = labels
        self.max_length = max_length
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        seq = self.sequences[idx][:self.max_length]  # Truncate
        label = self.labels[idx]
        
        # Pad sequence
        if len(seq) < self.max_length:
            seq = seq + [0] * (self.max_length - len(seq))
        
        return torch.tensor(seq, dtype=torch.long), torch.tensor(label, dtype=torch.float32)


class AttentionLayer(nn.Module):
    """Attention mechanism for sequence models."""
    
    def __init__(self, hidden_size):
        super(AttentionLayer, self).__init__()
        self.attention = nn.Linear(hidden_size, 1)
    
    def forward(self, lstm_output):
        # lstm_output: (batch, seq_len, hidden_size)
        attention_weights = torch.softmax(self.attention(lstm_output), dim=1)
        # attention_weights: (batch, seq_len, 1)
        
        # Weighted sum
        context = torch.sum(attention_weights * lstm_output, dim=1)
        # context: (batch, hidden_size)
        
        return context, attention_weights


class EmailClassifier(nn.Module):
    """BiLSTM with Attention for email scam detection."""
    
    def __init__(self, vocab_size, embedding_dim, lstm_units, max_length):
        super(EmailClassifier, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        self.lstm = nn.LSTM(
            embedding_dim,
            lstm_units,
            batch_first=True,
            bidirectional=True,
            dropout=0.3
        )
        
        # Attention on bidirectional output (lstm_units * 2)
        self.attention = AttentionLayer(lstm_units * 2)
        
        self.dropout1 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(lstm_units * 2, 64)
        self.relu1 = nn.ReLU()
        
        self.dropout2 = nn.Dropout(0.4)
        self.fc2 = nn.Linear(64, 32)
        self.relu2 = nn.ReLU()
        
        self.fc3 = nn.Linear(32, 1)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # x: (batch, seq_len)
        embedded = self.embedding(x)
        # embedded: (batch, seq_len, embedding_dim)
        
        lstm_out, _ = self.lstm(embedded)
        # lstm_out: (batch, seq_len, lstm_units * 2)
        
        context, _ = self.attention(lstm_out)
        # context: (batch, lstm_units * 2)
        
        x = self.dropout1(context)
        x = self.fc1(x)
        x = self.relu1(x)
        
        x = self.dropout2(x)
        x = self.fc2(x)
        x = self.relu2(x)
        
        x = self.fc3(x)
        output = self.sigmoid(x)
        
        return output


def preprocess_text(text):
    """Enhanced preprocessing for email text."""
    if text is None or pd.isna(text):
        return ""
    
    text = str(text).lower()
    
    # Remove URLs
    text = re.sub(r'http[s]?://\S+', ' ', text)
    text = re.sub(r'www\.\S+', ' ', text)
    
    # Remove email addresses
    text = re.sub(r'\S+@\S+', ' ', text)
    
    # Remove HTML tags
    text = re.sub(r'<[^>]+>', ' ', text)
    
    # Remove special characters but keep punctuation
    text = re.sub(r'[^a-z0-9\s\.\!\?]', ' ', text)
    
    # Remove multiple spaces
    text = re.sub(r'\s+', ' ', text)
    
    return text.strip()


def load_and_prepare_data(csv_path, sample_size=None):
    """Load CSV and prepare text + labels."""
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path, low_memory=False)
    
    if sample_size is not None and sample_size < len(df):
        print(f"Sampling {sample_size} rows from {len(df)} total rows...")
        df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)
    
    print(f"Dataset shape: {df.shape}")
    
    # Detect text and label columns
    text_cols = []
    for col in ['Subject', 'subject', 'Body', 'body', 'cleaned_body', 'text', 'message']:
        if col in df.columns:
            text_cols.append(col)
    
    if not text_cols:
        text_cols = [c for c in df.columns if df[c].dtype == object]
    
    label_col = None
    for col in df.columns:
        if col.lower() in ['label', 'fraud', 'is_fraud', 'scam', 'is_scam']:
            label_col = col
            break
    
    if not label_col:
        for col in df.columns:
            unique_vals = df[col].dropna().unique()
            if len(unique_vals) <= 3:
                vals_set = set([str(v).strip().lower() for v in unique_vals])
                if vals_set <= {"0", "1"} or vals_set <= {"true", "false"}:
                    label_col = col
                    break
    
    if not label_col:
        raise ValueError("Could not detect label column")
    
    print(f"Using text columns: {text_cols}")
    print(f"Using label column: {label_col}")
    
    # Combine text columns
    texts = df[text_cols].fillna("").agg(' '.join, axis=1).tolist()
    texts = [preprocess_text(t) for t in texts]
    
    # Process labels
    labels_raw = df[label_col].fillna(0).tolist()
    labels = []
    for v in labels_raw:
        s = str(v).strip().lower()
        if s in {'1', 'true', 't', 'yes', 'y', 'scam', 'fraud'}:
            labels.append(1)
        else:
            labels.append(0)
    
    labels = np.array(labels)
    
    print(f"Total samples: {len(texts)}")
    print(f"Label distribution: 0={np.sum(labels==0)}, 1={np.sum(labels==1)}")
    print(f"Class imbalance ratio: {np.sum(labels==1)/len(labels)*100:.2f}% positive")
    
    return texts, labels


def train_epoch(model, dataloader, criterion, optimizer, device, class_weights):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for sequences, labels in dataloader:
        sequences = sequences.to(device)
        labels = labels.to(device).unsqueeze(1)
        
        optimizer.zero_grad()
        outputs = model(sequences)
        
        # Apply class weights to loss
        # Get weights for each sample based on its label (need to access on CPU)
        label_indices = labels.cpu().squeeze().long().numpy()
        weights = torch.tensor([class_weights[idx] for idx in label_indices], device=device).unsqueeze(1)
        loss = criterion(outputs, labels)
        weighted_loss = (loss * weights).mean()
        
        weighted_loss.backward()
        optimizer.step()
        
        total_loss += weighted_loss.item()
        predicted = (outputs > 0.5).float()
        correct += (predicted == labels).sum().item()
        total += labels.size(0)
    
    avg_loss = total_loss / len(dataloader)
    accuracy = correct / total
    
    return avg_loss, accuracy


def evaluate(model, dataloader, criterion, device):
    """Evaluate model."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for sequences, labels in dataloader:
            sequences = sequences.to(device)
            labels = labels.to(device).unsqueeze(1)
            
            outputs = model(sequences)
            loss = criterion(outputs, labels)
            
            total_loss += loss.mean().item()
            predicted = (outputs > 0.5).float()
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
            
            all_preds.extend(predicted.cpu().numpy().flatten())
            all_labels.extend(labels.cpu().numpy().flatten())
    
    avg_loss = total_loss / len(dataloader)
    accuracy = correct / total
    
    return avg_loss, accuracy, all_preds, all_labels


def main():
    print("=" * 80)
    print("Training PyTorch Email Scam Detection Model")
    print("=" * 80)
    
    # Load data
    texts, labels = load_and_prepare_data(CSV_PATH, sample_size=None)
    
    # Split data
    X_temp, X_test, y_temp, y_test = train_test_split(
        texts, labels, test_size=TEST_SPLIT, random_state=42, stratify=labels
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=VALIDATION_SPLIT/(1-TEST_SPLIT), random_state=42, stratify=y_temp
    )
    
    print(f"\nTrain size: {len(X_train)}")
    print(f"Validation size: {len(X_val)}")
    print(f"Test size: {len(X_test)}")
    
    # Build tokenizer
    print(f"\nBuilding tokenizer with {NUM_WORDS} words...")
    tokenizer = SimpleTokenizer(num_words=NUM_WORDS, oov_token='<OOV>')
    tokenizer.fit_on_texts(X_train)
    
    # Save tokenizer
    with open(TOKENIZER_PATH, 'wb') as f:
        pickle.dump(tokenizer, f)
    print(f"Tokenizer saved to {TOKENIZER_PATH}")
    
    # Convert to sequences
    X_train_seq = tokenizer.texts_to_sequences(X_train)
    X_val_seq = tokenizer.texts_to_sequences(X_val)
    X_test_seq = tokenizer.texts_to_sequences(X_test)
    
    # Create datasets
    train_dataset = EmailDataset(X_train_seq, y_train, MAX_LENGTH)
    val_dataset = EmailDataset(X_val_seq, y_val, MAX_LENGTH)
    test_dataset = EmailDataset(X_test_seq, y_test, MAX_LENGTH)
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)
    
    # Compute class weights
    class_weights_array = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(y_train),
        y=y_train
    )
    class_weights = {i: w for i, w in enumerate(class_weights_array)}
    print(f"\nClass weights: {class_weights}")
    
    # Build model
    print(f"\nBuilding model...")
    # vocab_size needs to be NUM_WORDS + 1 because tokenizer uses indices 0 to NUM_WORDS
    # (0 for padding, 1 for OOV, 2 to NUM_WORDS for actual words)
    model = EmailClassifier(
        vocab_size=NUM_WORDS + 1,
        embedding_dim=EMBEDDING_DIM,
        lstm_units=LSTM_UNITS,
        max_length=MAX_LENGTH
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss and optimizer
    criterion = nn.BCELoss(reduction='none')
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    # Training loop
    print(f"\nTraining model for {EPOCHS} epochs...")
    best_val_loss = float('inf')
    patience = 5
    patience_counter = 0
    
    for epoch in range(EPOCHS):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device, class_weights)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
        
        print(f"Epoch {epoch+1}/{EPOCHS}")
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        
        scheduler.step(val_loss)
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc,
            }, MODEL_PATH)
            print(f"  ✓ Saved best model (val_loss: {val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\nEarly stopping triggered after {epoch+1} epochs")
                break
    
    # Load best model and evaluate on test set
    print("\n" + "=" * 80)
    print("Evaluating on test set...")
    checkpoint = torch.load(MODEL_PATH)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    test_loss, test_acc, test_preds, test_labels = evaluate(model, test_loader, criterion, device)
    
    print(f"\nTest Results:")
    print(f"  Loss: {test_loss:.4f}")
    print(f"  Accuracy: {test_acc:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(test_labels, test_preds, target_names=['Not Scam', 'Scam']))
    
    print("\nConfusion Matrix:")
    cm = confusion_matrix(test_labels, test_preds)
    print(cm)
    print(f"  [[TN={cm[0,0]}, FP={cm[0,1]}],")
    print(f"   [FN={cm[1,0]}, TP={cm[1,1]}]]")
    
    print("\n" + "=" * 80)
    print("Training complete!")
    print("=" * 80)
    print(f"\nFiles created:")
    print(f"  - {MODEL_PATH} (PyTorch model)")
    print(f"  - {TOKENIZER_PATH} (Tokenizer)")
    
    return model, tokenizer


if __name__ == '__main__':
    model, tokenizer = main()
