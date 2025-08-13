from flask import Flask, render_template, request, jsonify
import torch
import pandas as pd
import numpy as np
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from sentence_transformers import SentenceTransformer, util
import evaluate
import nltk
import warnings
import re
warnings.filterwarnings('ignore')

# Download required NLTK data
try:
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
except:
    pass

app = Flask(__name__)

# Global variables for models
model = None
tokenizer = None
embedder = None
rouge = None
bleu = None

def load_models():
    """Load all required models with proper error handling"""
    global model, tokenizer, embedder, rouge, bleu
    
    print("🔄 Loading GPT-2 model and tokenizer...")
    try:
        model_name = "gpt2"
        tokenizer = GPT2Tokenizer.from_pretrained(model_name)
        model = GPT2LMHeadModel.from_pretrained(model_name)
        
        # Set pad token to eos token
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        model.eval()
        print("✅ GPT-2 loaded successfully!")
        
    except Exception as e:
        print(f"❌ Error loading GPT-2: {e}")
        return False
    
    print("🔄 Loading sentence embedding model...")
    try:
        embedder = SentenceTransformer("all-MiniLM-L6-v2")
        print("✅ Sentence embedder loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading embedder: {e}")
        return False
    
    print("🔄 Loading evaluation metrics...")
    try:
        rouge = evaluate.load("rouge")
        bleu = evaluate.load("bleu")
        print("✅ Evaluation metrics loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading metrics: {e}")
        return False
    
    print("🎉 All models loaded successfully!")
    return True

class PromptingStrategies:
    """Class containing all prompting strategies with improved prompts"""
    
    @staticmethod
    def zero_shot_prompt(user_input):
        """Simple zero-shot prompting for one sentence continuation"""
        return f"{user_input}"
    
    @staticmethod
    def few_shot_prompt(user_input):
        """Few-shot prompting with examples for 3-4 sentences"""
        examples = f"""Example 1:
Story: The old music box began to play after decades of silence.
Continuation: Sarah recognized the melody immediately—it was the lullaby her grandmother used to hum. The haunting notes filled the dusty attic, bringing back memories she thought were lost forever. She carefully lifted the delicate box, noticing a hidden compartment underneath.

Example 2:
Story: The lighthouse keeper noticed something strange in the fog.
Continuation: A ship appeared through the mist, but it looked nothing like the modern vessels he was used to seeing. Its sails were tattered and its hull appeared to glow with an otherworldly light. As it drew closer, he realized no one was manning the wheel.

Now continue this story with 3-4 sentences:
Story: {user_input}
Continuation:"""
        return examples
    
    @staticmethod
    def chain_of_thought_prompt(user_input):
        """Chain-of-thought prompting for complete story development"""
        return f"""I need to continue this story: "{user_input}"

Let me think about this step by step:
- What's the setting and atmosphere?
- Who might be the main character?
- What conflict or mystery could develop?
- How can I build tension and create an engaging narrative?

Now I'll write a complete story continuation with multiple paragraphs:

{user_input} """

def get_strategy_parameters(strategy):
    """Get appropriate generation parameters for each strategy"""
    if strategy == "zero_shot":
        return {
            'max_new_tokens': 25,  # For 1 sentence
            'min_new_tokens': 10,
            'temperature': 0.6,
            'top_k': 40,
            'top_p': 0.9
        }
    elif strategy == "few_shot":
        return {
            'max_new_tokens': 80,  # For 3-4 sentences
            'min_new_tokens': 50,
            'temperature': 0.7,
            'top_k': 50,
            'top_p': 0.95
        }
    elif strategy == "chain_of_thought":
        return {
            'max_new_tokens': 250,  # For complete story - increased significantly
            'min_new_tokens': 150,  # Increased minimum to ensure longer output
            'temperature': 0.8,
            'top_k': 60,
            'top_p': 0.95
        }
    else:
        # Default parameters
        return {
            'max_new_tokens': 80,
            'min_new_tokens': 15,
            'temperature': 0.7,
            'top_k': 50,
            'top_p': 0.95
        }

def generate_story_continuation(prompt, strategy="zero_shot", user_max_tokens=None, user_temperature=None):
    """Generate story continuation with strategy-specific parameters"""
    try:
        global model, tokenizer
        if model is None or tokenizer is None:
            return "Error: Model not loaded. Please load the model first."
        
        # Get strategy-specific parameters
        params = get_strategy_parameters(strategy)
        
        # Override with user parameters if provided
        if user_max_tokens is not None:
            if strategy == "zero_shot":
                params['max_new_tokens'] = min(user_max_tokens, 30)  # Cap for zero-shot
            elif strategy == "few_shot":
                params['max_new_tokens'] = min(max(user_max_tokens, 50), 120)  # Range for few-shot
            else:  # chain_of_thought
                params['max_new_tokens'] = max(user_max_tokens, 150)  # Minimum for complete story - increased
        
        if user_temperature is not None:
            params['temperature'] = user_temperature
        
        # Encode input with proper truncation
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=350,  # Reduced to leave more room for generation
            padding=False
        )
        
        input_length = inputs['input_ids'].shape[1]
        
        # Generate with strategy-specific parameters
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=params['max_new_tokens'],
                min_new_tokens=params['min_new_tokens'],
                temperature=params['temperature'],
                top_k=params['top_k'],
                top_p=params['top_p'],
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.1,  # Reduced to allow more natural repetition
                num_return_sequences=1,
            )
        
        # Extract only the generated part
        generated_tokens = outputs[0][input_length:]
        generated_text = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        
        return generated_text
        
    except Exception as e:
        print(f"Generation error: {e}")
        return f"Error generating story continuation: {str(e)}"

class StoryEvaluator:
    """Evaluation system for story quality"""
    
    def __init__(self):
        global embedder, rouge, bleu
        self.embedder = embedder
        self.rouge = rouge
        self.bleu = bleu
    
    def evaluate_story_quality(self, generated_text, input_text, strategy="zero_shot"):
        """Evaluate story quality with strategy-specific metrics"""
        try:
            # Reference story for comparison
            reference = "and so began an adventure that would change everything forever."
            
            # 1. Semantic Coherence
            coherence = 0.0
            if self.embedder is not None:
                input_embedding = self.embedder.encode([input_text])
                generated_embedding = self.embedder.encode([generated_text])
                coherence = float(util.cos_sim(input_embedding, generated_embedding).item())
            
            # 2. ROUGE Score
            rouge_l = 0.0
            if self.rouge is not None:
                try:
                    rouge_scores = self.rouge.compute(
                        predictions=[generated_text],
                        references=[reference]
                    )
                    rouge_l = rouge_scores.get('rougeL', 0.0)
                except:
                    rouge_l = 0.0
            
            # 3. Strategy-specific quality metrics
            quality_score = self.calculate_narrative_quality(generated_text, strategy)
            
            return {
                'Coherence': round(max(0, coherence), 4),
                'ROUGE-L': round(rouge_l, 4),
                'Narrative_Quality': round(quality_score, 4),
                'Length': len(generated_text),
                'Word_Count': len(generated_text.split()),
                'Has_Dialogue': '"' in generated_text
            }
            
        except Exception as e:
            print(f"Evaluation error: {e}")
            return {
                'Coherence': 0.0,
                'ROUGE-L': 0.0,
                'Narrative_Quality': 0.0,
                'Length': 0,
                'Word_Count': 0,
                'Has_Dialogue': False
            }
    
    def calculate_narrative_quality(self, generated_text, strategy="zero_shot"):
        """Calculate narrative quality score based on strategy expectations"""
        score = 0.0
        word_count = len(generated_text.split())
        
        # Strategy-specific length expectations
        if strategy == "zero_shot":
            # Expect 1 sentence (8-25 words)
            if 8 <= word_count <= 25:
                score += 0.3
            # Should be concise and complete
            if generated_text.count('.') == 1 or generated_text.count('!') == 1 or generated_text.count('?') == 1:
                score += 0.2
                
        elif strategy == "few_shot":
            # Expect 3-4 sentences (30-80 words)
            if 30 <= word_count <= 80:
                score += 0.3
            sentence_count = generated_text.count('.') + generated_text.count('!') + generated_text.count('?')
            if 3 <= sentence_count <= 4:
                score += 0.2
                
        elif strategy == "chain_of_thought":
            # Expect complete story (100+ words) - increased expectation
            if word_count >= 100:
                score += 0.4  # Higher reward for meeting length
            elif word_count >= 80:
                score += 0.3  # Partial credit for decent length
            elif word_count >= 60:
                score += 0.2  # Some credit for moderate length
            
            sentence_count = generated_text.count('.') + generated_text.count('!') + generated_text.count('?')
            if sentence_count >= 6:
                score += 0.3  # Reward for multiple sentences
            elif sentence_count >= 4:
                score += 0.2
        
        # Check for dialogue
        if '"' in generated_text:
            score += 0.1
        
        # Check for creative/narrative elements
        creative_words = ['mysterious', 'strange', 'whisper', 'shadow', 'dream', 'secret', 
                         'ancient', 'magic', 'suddenly', 'slowly', 'revealed', 'discovered', 
                         'appeared', 'glowing', 'haunting', 'eerie', 'magnificent', 'darkness',
                         'moonlight', 'footsteps', 'silence', 'echo', 'emerged', 'vanished']
        creative_count = sum(1 for word in creative_words if word in generated_text.lower())
        if creative_count > 0:
            score += min(0.2, creative_count * 0.03)
        
        # Check for proper sentence structure
        if '.' in generated_text and word_count > 5:
            score += 0.1
        
        # Penalize repetitive content
        words = generated_text.lower().split()
        if len(words) > 0 and len(set(words)) / len(words) > 0.7:
            score += 0.1
        
        return min(1.0, score)

def clean_generated_text_for_display(generated_text, input_text, strategy):
    """Clean generated text for better display based on strategy"""
    
    if strategy == "few_shot":
        # Remove example text and continuation markers
        if "Continuation:" in generated_text:
            parts = generated_text.split("Continuation:")
            if len(parts) > 1:
                generated_text = parts[-1].strip()
        
        # Remove the input story if it appears
        if generated_text.startswith(input_text):
            generated_text = generated_text[len(input_text):].strip()
        
        # Remove common markers
        markers = ["continuation:", "story continuation:", "the story continues:", "here's the continuation:"]
        for marker in markers:
            if generated_text.lower().startswith(marker):
                generated_text = generated_text[len(marker):].strip()
    
    elif strategy == "chain_of_thought":
        # Look for the actual story part after the thinking process
        story_start_patterns = [
            input_text.strip(),  # Look for where the actual story continuation begins
            "Now I'll write",
            "Here's the story",
            "The story continues",
        ]
        
        # Find where the actual story begins
        story_start = -1
        for pattern in story_start_patterns:
            if pattern in generated_text:
                pattern_pos = generated_text.find(pattern)
                if pattern == input_text.strip():
                    # If we found the input text, start after it
                    story_start = pattern_pos + len(pattern)
                    break
                else:
                    # Look for the end of the pattern line and start after it
                    newline_pos = generated_text.find('\n', pattern_pos)
                    if newline_pos != -1:
                        story_start = newline_pos + 1
                        break
        
        # If we found a story start point, extract from there
        if story_start > 0:
            generated_text = generated_text[story_start:].strip()
        
        # Remove any remaining thinking process text at the beginning
        thinking_patterns = [
            r'^.*?step by step.*?$',
            r'^.*?think about.*?$',
            r'^.*?setting and atmosphere.*?$',
            r'^.*?main character.*?$',
            r'^.*?conflict or mystery.*?$',
            r'^.*?build tension.*?$',
            r'^.*?I need to.*?$',
            r'^.*?Let me.*?$'
        ]
        
        for pattern in thinking_patterns:
            generated_text = re.sub(pattern, '', generated_text, flags=re.MULTILINE | re.IGNORECASE)
        
        # Clean up any bullet points or dashes at the start of lines
        generated_text = re.sub(r'^[\s\-\*\•]+', '', generated_text, flags=re.MULTILINE)
        
        # Remove any remaining input text at the start
        if generated_text.startswith(input_text):
            generated_text = generated_text[len(input_text):].strip()
    
    elif strategy == "zero_shot":
        # For zero-shot, ensure we have just one sentence
        sentences = re.split(r'[.!?]+', generated_text)
        if sentences and sentences[0].strip():
            generated_text = sentences[0].strip()
            if not any(generated_text.endswith(p) for p in ['.', '!', '?']):
                generated_text += '.'
    
    # General cleanup
    generated_text = generated_text.strip()
    generated_text = re.sub(r'\s+', ' ', generated_text)  # Normalize whitespace
    generated_text = re.sub(r'\n\s*\n', '\n\n', generated_text)  # Normalize paragraph breaks
    
    # Remove common unwanted patterns at the start
    unwanted_patterns = [
        r'^(and then|next|after that|suddenly)\s*,?\s*',
        r'^(the story continues?:?)\s*',
        r'^(here\'?s what happens?:?)\s*',
        r'^(continuation:?)\s*',
        r'^\s*[\-\*\•]\s*'
    ]
    
    for pattern in unwanted_patterns:
        generated_text = re.sub(pattern, '', generated_text, flags=re.IGNORECASE)
    
    return generated_text.strip()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/generate', methods=['POST'])
def generate():
    try:
        data = request.get_json()
        starter_text = data.get('starter_text', '').strip()
        strategy = data.get('strategy', 'zero_shot')
        max_tokens = data.get('max_tokens', None)
        temperature = data.get('temperature', None)
        
        if not starter_text:
            return jsonify({'error': 'Please provide a story starter text'}), 400
        
        # Check if model is loaded
        if model is None or tokenizer is None:
            return jsonify({'error': 'Model not loaded. Please load the model first.'}), 400
        
        # Get the appropriate prompt based on strategy
        strategies = PromptingStrategies()
        if strategy == 'zero_shot':
            prompt = strategies.zero_shot_prompt(starter_text)
        elif strategy == 'few_shot':
            prompt = strategies.few_shot_prompt(starter_text)
        elif strategy == 'chain_of_thought':
            prompt = strategies.chain_of_thought_prompt(starter_text)
        else:
            return jsonify({'error': 'Invalid strategy'}), 400
        
        # Generate the story continuation with strategy-specific parameters
        raw_continuation = generate_story_continuation(
            prompt, 
            strategy=strategy, 
            user_max_tokens=max_tokens, 
            user_temperature=temperature
        )
        
        # Clean the generated text for display
        continuation = clean_generated_text_for_display(raw_continuation, starter_text, strategy)
        
        # Evaluate the result
        evaluator = StoryEvaluator()
        metrics = evaluator.evaluate_story_quality(continuation, starter_text, strategy)
        
        return jsonify({
            'success': True,
            'continuation': continuation,
            'full_prompt': prompt,
            'strategy': strategy,
            'metrics': metrics
        })
        
    except Exception as e:
        return jsonify({'error': f'Generation failed: {str(e)}'}), 500

@app.route('/generate_all', methods=['POST'])
def generate_all():
    """Generate continuations for all three strategies with appropriate lengths"""
    try:
        data = request.get_json()
        starter_text = data.get('starter_text', '').strip()
        max_tokens = data.get('max_tokens', None)  # This will be strategy-specific now
        temperature = data.get('temperature', None)
        
        if not starter_text:
            return jsonify({'error': 'Please provide a story starter text'}), 400
        
        # Check if model is loaded
        if model is None or tokenizer is None:
            return jsonify({'error': 'Model not loaded. Please load the model first.'}), 400
        
        strategies = PromptingStrategies()
        techniques = {
            "Zero-shot": ("zero_shot", strategies.zero_shot_prompt),
            "Few-shot": ("few_shot", strategies.few_shot_prompt),
            "Chain-of-thought": ("chain_of_thought", strategies.chain_of_thought_prompt)
        }
        
        results = {}
        evaluator = StoryEvaluator()
        
        for technique_name, (strategy_key, prompt_function) in techniques.items():
            try:
                # Generate prompt
                prompt = prompt_function(starter_text)
                
                # Generate story continuation with strategy-specific parameters
                raw_generated_text = generate_story_continuation(
                    prompt, 
                    strategy=strategy_key, 
                    user_max_tokens=max_tokens, 
                    user_temperature=temperature
                )
                
                # Clean the generated text
                generated_text = clean_generated_text_for_display(raw_generated_text, starter_text, strategy_key)
                
                # Evaluate quality with strategy context
                metrics = evaluator.evaluate_story_quality(generated_text, starter_text, strategy_key)
                
                # Store results
                results[strategy_key] = {
                    'continuation': generated_text,
                    'full_prompt': prompt,
                    'strategy': technique_name,
                    'metrics': metrics
                }
                
            except Exception as e:
                print(f"Error with {technique_name}: {e}")
                results[strategy_key] = {
                    'error': str(e),
                    'continuation': f"Error generating continuation: {str(e)}",
                    'full_prompt': "Error occurred",
                    'strategy': technique_name,
                    'metrics': {}
                }
        
        return jsonify({
            'success': True,
            'results': results,
            'starter_text': starter_text
        })
        
    except Exception as e:
        return jsonify({'error': f'Generation failed: {str(e)}'}), 500

@app.route('/load_model', methods=['POST'])
def load_model_route():
    try:
        global model, tokenizer, embedder, rouge, bleu
        
        if model is None:
            print("Starting model loading process...")
            success = load_models()
            if success:
                if model is not None and tokenizer is not None:
                    print("Models loaded successfully")
                    return jsonify({'success': True, 'message': 'All models loaded successfully!'})
                else:
                    print("Model loading failed - models not properly initialized")
                    return jsonify({'error': 'Model loading failed'}), 500
            else:
                return jsonify({'error': 'Failed to load models'}), 500
        else:
            return jsonify({'success': True, 'message': 'Models already loaded'})
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        return jsonify({'error': f'Failed to load model: {str(e)}'}), 500

@app.route('/health')
def health():
    global model, tokenizer, embedder, rouge, bleu
    all_loaded = all([
        model is not None, 
        tokenizer is not None, 
        embedder is not None, 
        rouge is not None, 
        bleu is not None
    ])
    
    return jsonify({
        'status': 'healthy', 
        'model_loaded': model is not None,
        'tokenizer_loaded': tokenizer is not None,
        'embedder_loaded': embedder is not None,
        'rouge_loaded': rouge is not None,
        'bleu_loaded': bleu is not None,
        'all_components_loaded': all_loaded
    })

@app.route('/test_model', methods=['POST'])
def test_model():
    """Test endpoint to verify model is working with strategy-specific generation"""
    try:
        global model, tokenizer
        if model is None or tokenizer is None:
            return jsonify({'error': 'Model not loaded'}), 400
        
        # Test with a simple story prompt
        test_input = "The mysterious door opened slowly"
        strategies = PromptingStrategies()
        
        results = {}
        
        # Test all strategies
        strategy_configs = {
            'zero_shot': strategies.zero_shot_prompt,
            'few_shot': strategies.few_shot_prompt,
            'chain_of_thought': strategies.chain_of_thought_prompt
        }
        
        for strategy_name, prompt_func in strategy_configs.items():
            prompt = prompt_func(test_input)
            test_continuation = generate_story_continuation(prompt, strategy=strategy_name)
            cleaned_continuation = clean_generated_text_for_display(test_continuation, test_input, strategy_name)
            
            results[strategy_name] = {
                'continuation': cleaned_continuation,
                'word_count': len(cleaned_continuation.split()),
                'character_count': len(cleaned_continuation)
            }
        
        return jsonify({
            'success': True,
            'message': 'Model is working correctly with all strategies',
            'test_input': test_input,
            'results': results,
            'model_type': type(model).__name__,
            'tokenizer_type': type(tokenizer).__name__
        })
    except Exception as e:
        return jsonify({'error': f'Model test failed: {str(e)}'}), 500

if __name__ == '__main__':
    print("🚀 Starting Flask application...")
    print("🔄 Pre-loading models...")
    success = load_models()
    if success:
        print("✅ Models loaded successfully at startup!")
    else:
        print("❌ Failed to load models at startup, will load on demand")
    
    app.run(debug=False, host='0.0.0.0', port=5000)