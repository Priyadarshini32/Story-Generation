# Story Completion - LLM Prompting Strategies

A Flask web application that demonstrates different prompting strategies (Zero-shot, Few-shot, Chain-of-Thought) for story completion using the GPT-2 model.

## Features

- **Three Prompting Strategies:**

  - **Zero-shot**: Direct continuation without examples
  - **Few-shot**: Provides examples to guide the model's output style
  - **Chain-of-Thought**: Breaks down the thinking process step-by-step

- **Interactive Web Interface:**

  - Beautiful, responsive UI
  - Real-time story generation
  - Side-by-side comparison of strategies
  - Adjustable generation parameters (temperature, max tokens)

- **Complete Evaluation:**
  - ROUGE and BLEU metrics support
  - Length and coherence comparison
  - Strategy performance analysis

## Installation

1. **Clone or download the project files**

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Flask application:**

   ```bash
   python app.py
   ```

4. **Open your browser and go to:**
   ```
   http://localhost:5000
   ```

## Usage

1. **Load the Model:**

   - Click "Load Model" to initialize the GPT-2 model
   - This may take a few moments on first run as it downloads the model

2. **Enter Story Starter:**

   - Type your story beginning in the text area
   - Use the quick example buttons for inspiration

3. **Choose Generation Method:**

   - **Generate All**: Creates continuations using all three strategies
   - **Generate Single**: Choose one specific strategy

4. **Adjust Settings:**

   - **Max Tokens**: Control the length of generated text (20-250)
   - **Temperature**: Control creativity/randomness (0.1-1.5)

5. **View Results:**
   - Compare outputs from different strategies
   - See the full prompts used for each strategy
   - View summary comparison table

## Project Structure

```
|
├── app.py                      # Main Flask application
├── templates/
│   └── index.html              # Web interface
├── requirements.txt            # Python dependencies
├── run.py
├── test_app.py                 # to test app
├── test_model.py               # to test models
├── README.md                   # This file
```

## Technical Details

- **Model**: GPT-2 (via HuggingFace Transformers)
- **Framework**: Flask web framework
- **Frontend**: HTML5, CSS3, JavaScript (vanilla)
- **Evaluation**: ROUGE and BLEU metrics, semantic similarity (sentence-transformers)

## API Endpoints

- `GET /` - Main web interface
- `POST /load_model` - Load the language model
- `POST /generate` - Generate story continuation with single strategy
- `POST /generate_all` - Generate with all strategies and compare
- `GET /health` - Check application and model status

## Customization

### Using Different Models

To use a larger model, modify the `load_models()` function in `app.py`:

```python
def load_models():
    model_name = "gpt2-large"  # Change from 'gpt2'
    # ... rest of the function
```

### Adding New Prompting Strategies

Add new methods to the `PromptingStrategies` class:

```python
@staticmethod
def your_new_strategy(user_input):
    return f"Your custom prompt template: {user_input}"
```

## Troubleshooting

- **Model loading fails**: Ensure you have sufficient disk space and internet connection
- **Slow generation**: The model runs on CPU by default. For faster performance, ensure CUDA is available
- **Memory issues**: Use the smaller `gpt2` model instead of larger variants

## Academic Use

This project is designed for educational purposes and demonstrates:

- Different prompting strategies for language models
- Web application development with Flask
- Real-time AI text generation
- Comparative analysis of AI outputs
