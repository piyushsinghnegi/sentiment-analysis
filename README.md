# LLMOps – Context-Aware Sentiment Analysis

## Overview
LLMOps uses a large language model (LLM) to perform **context-aware sentiment analysis**.  

## Setup
1. Clone the repo:
```bash
git clone <repo-url>
cd llmops
```
2. Install dependencies:
```bash
pip install -r requirements.txt
```
3. Download dataset and model:
```bash
python load_model.py
python load_dataset.py
```
4. Run infrence:
```bash 
python inference.py
```