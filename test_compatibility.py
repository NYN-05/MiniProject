"""Test script to verify all files are compatible."""

import sys

print("\n" + "="*60)
print("TESTING FILE COMPATIBILITY")
print("="*60 + "\n")

# Test 1: Import core modules
print("Test 1: Importing core modules...")
try:
    from train_improved_model_pytorch import SimpleTokenizer, EmailClassifier, AttentionLayer
    print("  ✅ train_improved_model_pytorch.py - OK")
except Exception as e:
    print(f"  ❌ train_improved_model_pytorch.py - FAILED: {e}")
    sys.exit(1)

# Test 2: Import detection module
print("\nTest 2: Importing detection module...")
try:
    from detect_scam_improved import predict_improved, load_model_and_tokenizer, IMPROVED_THRESHOLD
    print("  ✅ detect_scam_improved.py - OK")
except Exception as e:
    print(f"  ❌ detect_scam_improved.py - FAILED: {e}")
    sys.exit(1)

# Test 3: Import web app
print("\nTest 3: Importing web application...")
try:
    from app_improved import app, get_model_and_tokenizer
    print("  ✅ app_improved.py - OK")
except Exception as e:
    print(f"  ❌ app_improved.py - FAILED: {e}")
    sys.exit(1)

# Test 4: Check constants consistency
print("\nTest 4: Checking constants consistency...")
from train_improved_model_pytorch import NUM_WORDS as TRN_NW, MAX_LENGTH as TRN_ML
from detect_scam_improved import NUM_WORDS as DET_NW, MAX_LENGTH as DET_ML

if TRN_NW == DET_NW == 15000:
    print(f"  ✅ NUM_WORDS consistent: {TRN_NW}")
else:
    print(f"  ❌ NUM_WORDS mismatch: train={TRN_NW}, detect={DET_NW}")
    sys.exit(1)

if TRN_ML == DET_ML == 300:
    print(f"  ✅ MAX_LENGTH consistent: {TRN_ML}")
else:
    print(f"  ❌ MAX_LENGTH mismatch: train={TRN_ML}, detect={DET_ML}")
    sys.exit(1)

print(f"  ✅ IMPROVED_THRESHOLD: {IMPROVED_THRESHOLD}")

# Test 5: Test detection functionality
print("\nTest 5: Testing detection functionality...")
try:
    result = predict_improved(
        text="Test email content",
        threshold=0.5
    )
    print(f"  ✅ Detection works: {result['label']} (score: {result['final_score']:.4f})")
except Exception as e:
    print(f"  ❌ Detection failed: {e}")
    sys.exit(1)

print("\n" + "="*60)
print("✅ ALL COMPATIBILITY TESTS PASSED!")
print("="*60)
print("\nSummary:")
print("  • All imports successful")
print("  • Constants consistent")
print("  • Detection functional")
print("  • Web app ready")
print("\nFiles are fully compatible! 🎉\n")
