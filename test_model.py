#!/usr/bin/env python3
"""
Simple test script to verify model loading works correctly.
Run this to test if the model can be loaded without Flask.
"""

import torch
import pandas as pd
import numpy as np
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from sentence_transformers import SentenceTransformer, util
import evaluate
import nltk
import warnings
warnings.filterwarnings('ignore')

def test_model_loading():
    """Test if the model can be loaded successfully"""
    print("🧪 Testing Model Loading...")
    print("=" * 50)
    
    try:
        # Test 1: Load tokenizer
        print("1. Loading tokenizer...")
        tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        print("✅ Tokenizer loaded successfully")
        
        # Test 2: Load model
        print("2. Loading model...")
        model = GPT2LMHeadModel.from_pretrained('gpt2')
        model.eval()
        print("✅ Model loaded successfully")
        
        # Test 3: Check device
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"3. Using device: {device}")
        
        # Test 4: Move model to device
        print("4. Moving model to device...")
        model.to(device)
        print("✅ Model moved to device successfully")
        
        # Test 5: Simple generation test
        print("5. Testing generation...")
        test_prompt = "The rain poured as Maya opened the letter..."
        
        # Encode input with proper truncation - EXACTLY as in notebook
        inputs = tokenizer(
            test_prompt,
            return_tensors="pt",
            truncation=True,
            max_length=400,
            padding=False
        )
        
        input_length = inputs['input_ids'].shape[1]
        
        # Generate with optimized parameters - EXACTLY as in notebook
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=80,
                min_new_tokens=15,
                temperature=0.7,
                top_k=50,
                top_p=0.95,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.15,
                num_return_sequences=1,
            )
        
        # Extract only the generated part
        generated_tokens = outputs[0][input_length:]
        generated_text = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        
        print(f"✅ Generation successful!")
        print(f"   Input: {test_prompt}")
        print(f"   Output: {generated_text}")
        
        # Test 6: Load sentence embedder
        print("6. Loading sentence embedder...")
        embedder = SentenceTransformer("all-MiniLM-L6-v2")
        print("✅ Sentence embedder loaded successfully")
        
        # Test 7: Load evaluation metrics
        print("7. Loading evaluation metrics...")
        rouge = evaluate.load('rouge')
        bleu = evaluate.load('bleu')
        print("✅ Evaluation metrics loaded successfully")
        
        print("\n🎉 All tests passed! Model is working correctly.")
        return True
        
    except Exception as e:
        print(f"\n❌ Test failed: {str(e)}")
        print(f"Error type: {type(e).__name__}")
        return False

if __name__ == "__main__":
    success = test_model_loading()
    if success:
        print("\n✅ You can now run the Flask application!")
    else:
        print("\n❌ Please fix the model loading issue before running Flask.")
