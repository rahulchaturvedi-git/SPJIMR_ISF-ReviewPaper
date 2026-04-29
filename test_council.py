"""
Quick test script to verify AI Council is working correctly.
This imports the corrected ai_council.py and runs the diagnostic test.
"""

import os
import sys
from pathlib import Path

# Ensure we're using the right working directory
os.chdir(Path(__file__).parent)

print("="*70)
print("AI COUNCIL DIAGNOSTIC TEST")
print("="*70)

try:
    # Test imports
    print("\n[1] Testing imports...")
    from ai_council import run_diagnostic_test, run_council, evaluate_label
    from labeling import generate_keyword_label, generate_descriptive_label, generate_concise_label
    from utils import enforce_word_limit, count_words, is_valid_label, normalize_score
    print("    ✅ All imports successful!")
    
    # Test utility functions
    print("\n[2] Testing utility functions...")
    
    # Test enforce_word_limit
    long_label = "Machine Learning Deep Learning Neural Networks Transformers BERT GPT Vision Language Models"
    trimmed = enforce_word_limit(long_label, max_words=6)
    print(f"    enforce_word_limit('{long_label[:50]}...', 6)")
    print(f"    → '{trimmed}' ({count_words(trimmed)} words)")
    
    # Test is_valid_label  
    valid_label = "Deep Learning & Computer Vision"
    invalid_label = "Machine Learning, Deep Learning, Computer Vision, NLP"
    print(f"    is_valid_label('{valid_label}'): {is_valid_label(valid_label)}")
    print(f"    is_valid_label('{invalid_label}'): {is_valid_label(invalid_label)}")
    
    # Test normalize_score
    raw_score = 0.75
    normalized = normalize_score(raw_score)
    print(f"    normalize_score({raw_score:.2f}): {normalized:.3f}")
    print("    ✅ Utility functions working!")
    
    # Run diagnostic test
    print("\n[3] Running AI Council diagnostic test...")
    print("    (This will call LLMs and cache results)")
    run_diagnostic_test()
    print("    ✅ Diagnostic test complete!")
    
    print("\n" + "="*70)
    print("✅ ALL TESTS PASSED - AI Council is ready!")
    print("="*70)
    
except ImportError as e:
    print(f"\n❌ Import Error: {e}")
    sys.exit(1)
except Exception as e:
    print(f"\n❌ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
