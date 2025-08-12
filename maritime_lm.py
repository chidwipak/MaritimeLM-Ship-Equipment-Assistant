#!/usr/bin/env python3
"""
MaritimeLM: Domain-Adapted Language Model for Ship Equipment Intelligence

This module implements a complete pipeline for fine-tuning a Large Language Model (LLM)
on maritime domain documents using LoRA (Low-Rank Adaptation) for parameter-efficient
training. The system extracts text from maritime PDF documents, processes them into
training chunks, and fine-tunes Mistral-7B to create a specialized maritime AI assistant.

Author: Chidwipak Kuppani
Project: MaritimeLM - Ship Equipment Intelligence
Created: August 2025

Technical Stack:
    - Base Model: Mistral-7B-v0.3 (4-bit quantized)
    - Fine-tuning: LoRA with rank=128 via Unsloth
    - PDF Processing: PyMuPDF (fitz)
    - Training Framework: HuggingFace TRL (SFTTrainer)

Note: This project was originally developed on a remote college computing system.
It is being pushed to GitHub for portfolio purposes to showcase ML/DL skills for
research internship applications.
"""

# =============================================================================
# IMPORTS AND DEPENDENCIES
# =============================================================================

import os
import re
import sys
from typing import List, Optional, Dict, Any
from pathlib import Path

import torch
import fitz  # PyMuPDF for PDF processing
from tqdm import tqdm
from datasets import Dataset

# Unsloth for optimized LLM training
from unsloth import FastLanguageModel

# HuggingFace components
from peft import PeftModel
from trl import SFTConfig, SFTTrainer


# =============================================================================
# CONFIGURATION CONSTANTS
# =============================================================================

# Model Configuration
MODEL_NAME: str = "unsloth/mistral-7b-v0.3-bnb-4bit"
MAX_SEQUENCE_LENGTH: int = 2048
DTYPE: Optional[str] = None  # Auto-detection for optimal performance
LOAD_IN_4BIT: bool = True  # 4-bit quantization for memory efficiency

# LoRA Configuration
LORA_RANK: int = 128  # Higher rank for complex domain knowledge
LORA_ALPHA: int = 32  # Scaling factor for LoRA
LORA_DROPOUT: float = 0.0  # Optimized setting (0 is faster)
LORA_TARGET_MODULES: List[str] = [
    "q_proj", "k_proj", "v_proj", "o_proj",  # Attention layers
    "gate_proj", "up_proj", "down_proj",      # MLP layers
    "embed_tokens", "lm_head"                  # Embedding layers for continual pretraining
]

# Training Configuration
BATCH_SIZE: int = 1  # Memory-efficient batching
GRADIENT_ACCUMULATION_STEPS: int = 8  # Effective batch size = 8
MAX_TRAINING_STEPS: int = 100  # Adjust based on dataset size
LEARNING_RATE: float = 2e-4  # Optimal for LoRA fine-tuning
LOGGING_STEPS: int = 10  # Training progress logging frequency
RANDOM_SEED: int = 3407  # For reproducibility
OUTPUT_DIR: str = "outputs_maritime_lm"

# Text Processing Configuration
CHUNK_SIZE: int = 1024  # Optimal for Mistral's context window
CHUNK_OVERLAP: int = 200  # Context preservation across boundaries

# Inference Configuration
INFERENCE_MAX_TOKENS: int = 350
INFERENCE_TEMPERATURE: float = 0.7
INFERENCE_TOP_P: float = 0.9
INFERENCE_TOP_K: int = 50
INFERENCE_REPETITION_PENALTY: float = 1.5


# =============================================================================
# PDF PROCESSING FUNCTIONS
# =============================================================================

def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extract text content from a PDF document using PyMuPDF.
    
    This function opens a PDF file and extracts all text content from each page,
    preserving the reading order and basic formatting. PyMuPDF (fitz) is used
    for its superior text extraction capabilities.
    
    Args:
        pdf_path: Absolute or relative path to the PDF file.
        
    Returns:
        Concatenated text content from all pages, separated by newlines.
        
    Raises:
        FileNotFoundError: If the specified PDF file does not exist.
        RuntimeError: If PDF parsing fails.
        
    Example:
        >>> text = extract_text_from_pdf("/path/to/maritime_manual.pdf")
        >>> print(f"Extracted {len(text)} characters")
    """
    extracted_text = ""
    
    try:
        pdf_document = fitz.open(pdf_path)
        
        for page in pdf_document:
            page_text = page.get_text()
            extracted_text += page_text + "\n"
            
        pdf_document.close()
        
    except Exception as error:
        print(f"Error extracting text from {pdf_path}: {error}")
        raise
        
    return extracted_text


def chunk_text(
    text: str, 
    chunk_size: int = CHUNK_SIZE, 
    overlap: int = CHUNK_OVERLAP
) -> List[str]:
    """
    Split text into overlapping chunks for training.
    
    This function implements a sliding window approach to divide large documents
    into smaller chunks suitable for LLM training. The overlap ensures context
    is preserved across chunk boundaries, which is crucial for maintaining
    semantic coherence.
    
    Args:
        text: The input text to be chunked.
        chunk_size: Maximum number of characters per chunk (default: 1024).
        overlap: Number of overlapping characters between chunks (default: 200).
        
    Returns:
        List of text chunks with specified overlap.
        
    Note:
        The chunking strategy uses character-based splitting for simplicity.
        For production use, consider token-based or sentence-aware chunking.
        
    Example:
        >>> chunks = chunk_text(long_document, chunk_size=1024, overlap=200)
        >>> print(f"Created {len(chunks)} training chunks")
    """
    chunks = []
    current_position = 0
    
    while current_position < len(text):
        end_position = min(current_position + chunk_size, len(text))
        chunk = text[current_position:end_position]
        chunks.append(chunk)
        current_position += chunk_size - overlap
        
    return chunks


def process_pdf_directory(pdf_folder: str) -> List[str]:
    """
    Process all PDF files in a directory and extract text.
    
    This function scans a directory for PDF files, extracts text from each,
    and returns a list of all extracted texts. Progress is displayed using
    a tqdm progress bar.
    
    Args:
        pdf_folder: Path to the directory containing PDF files.
        
    Returns:
        List of extracted text strings, one per PDF file.
        
    Raises:
        ValueError: If the specified directory does not exist.
        
    Example:
        >>> texts = process_pdf_directory("/data/maritime_documents")
        >>> print(f"Processed {len(texts)} PDF documents")
    """
    if not os.path.isdir(pdf_folder):
        raise ValueError(f"Directory does not exist: {pdf_folder}")
    
    all_texts = []
    
    # Find all PDF files in the directory
    pdf_files = [f for f in os.listdir(pdf_folder) if f.lower().endswith(".pdf")]
    
    print(f"Found {len(pdf_files)} PDF files in {pdf_folder}")
    
    for filename in tqdm(pdf_files, desc="Extracting text from PDFs"):
        pdf_path = os.path.join(pdf_folder, filename)
        try:
            text = extract_text_from_pdf(pdf_path)
            all_texts.append(text)
        except Exception as error:
            print(f"Warning: Skipping {filename} due to error: {error}")
            continue
            
    print(f"Successfully extracted text from {len(all_texts)} PDFs")
    
    return all_texts


def create_training_dataset(texts: List[str]) -> Dataset:
    """
    Create a HuggingFace Dataset from extracted texts.
    
    This function chunks all input texts and creates a Dataset object
    suitable for training with the TRL SFTTrainer.
    
    Args:
        texts: List of extracted text content from documents.
        
    Returns:
        HuggingFace Dataset with 'text' column containing training chunks.
        
    Example:
        >>> dataset = create_training_dataset(extracted_texts)
        >>> print(f"Created dataset with {len(dataset)} training examples")
    """
    all_chunks = []
    
    for text in texts:
        chunks = chunk_text(text)
        all_chunks.extend(chunks)
        
    print(f"Total training chunks created: {len(all_chunks)}")
    
    dataset = Dataset.from_list([{"text": chunk} for chunk in all_chunks])
    
    return dataset


# =============================================================================
# MODEL LOADING AND CONFIGURATION
# =============================================================================

def load_base_model(
    model_name: str = MODEL_NAME,
    max_seq_length: int = MAX_SEQUENCE_LENGTH,
    dtype: Optional[str] = DTYPE,
    load_in_4bit: bool = LOAD_IN_4BIT
) -> tuple:
    """
    Load the base Mistral-7B model with 4-bit quantization.
    
    This function initializes the base language model using Unsloth's
    FastLanguageModel for optimized loading and inference. 4-bit quantization
    significantly reduces memory usage while maintaining model quality.
    
    Args:
        model_name: HuggingFace model identifier (default: Mistral-7B-4bit).
        max_seq_length: Maximum sequence length for model (default: 2048).
        dtype: Data type for model weights (None for auto-detection).
        load_in_4bit: Whether to use 4-bit quantization (default: True).
        
    Returns:
        Tuple of (model, tokenizer) ready for fine-tuning or inference.
        
    Note:
        Unsloth provides ~2x faster training compared to standard implementations.
    """
    print("Loading base model...")
    print(f"  Model: {model_name}")
    print(f"  Max sequence length: {max_seq_length}")
    print(f"  4-bit quantization: {load_in_4bit}")
    
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        dtype=dtype,
        load_in_4bit=load_in_4bit,
    )
    
    print("Base model loaded successfully!")
    
    return model, tokenizer


def configure_lora(
    model,
    rank: int = LORA_RANK,
    target_modules: List[str] = LORA_TARGET_MODULES,
    lora_alpha: int = LORA_ALPHA,
    lora_dropout: float = LORA_DROPOUT
):
    """
    Configure LoRA (Low-Rank Adaptation) for parameter-efficient fine-tuning.
    
    LoRA dramatically reduces the number of trainable parameters while maintaining
    model quality. This configuration targets both attention and embedding layers
    for comprehensive domain adaptation.
    
    Args:
        model: The base language model to apply LoRA to.
        rank: LoRA rank - higher values capture more complex patterns (default: 128).
        target_modules: List of module names to apply LoRA to.
        lora_alpha: Scaling factor for LoRA updates (default: 32).
        lora_dropout: Dropout rate for LoRA layers (default: 0.0).
        
    Returns:
        Model with LoRA adapters configured for training.
        
    Technical Details:
        - r=128: Higher rank for complex maritime domain relationships
        - use_rslora=True: Rank-stabilized LoRA for training stability
        - use_gradient_checkpointing="unsloth": 30% VRAM reduction
    """
    print("Configuring LoRA adapters...")
    print(f"  Rank: {rank}")
    print(f"  Alpha: {lora_alpha}")
    print(f"  Target modules: {target_modules}")
    
    model = FastLanguageModel.get_peft_model(
        model,
        r=rank,
        target_modules=target_modules,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",  # Memory optimization
        use_gradient_checkpointing="unsloth",  # 30% VRAM reduction
        random_state=RANDOM_SEED,
        use_rslora=True,  # Rank-stabilized LoRA for training stability
        loftq_config=None,
    )
    
    print("LoRA configuration complete!")
    
    return model


# =============================================================================
# TRAINING FUNCTIONS
# =============================================================================

def train_model(
    model,
    tokenizer,
    dataset: Dataset,
    output_dir: str = OUTPUT_DIR,
    max_steps: int = MAX_TRAINING_STEPS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE
):
    """
    Train the model using Supervised Fine-Tuning (SFT).
    
    This function sets up and executes the training loop using TRL's SFTTrainer.
    Training uses 8-bit AdamW optimizer and gradient accumulation for memory
    efficiency on limited GPU resources.
    
    Args:
        model: The LoRA-configured model to train.
        tokenizer: The tokenizer for the model.
        dataset: Training dataset containing text chunks.
        output_dir: Directory to save training outputs.
        max_steps: Maximum number of training steps.
        batch_size: Per-device training batch size.
        learning_rate: Learning rate for the optimizer.
        
    Returns:
        Trained model after fine-tuning.
        
    Training Configuration:
        - Effective batch size: batch_size * gradient_accumulation_steps
        - Optimizer: AdamW 8-bit (memory efficient)
        - Logging: Every 10 steps
    """
    print("\nStarting training...")
    print(f"  Dataset size: {len(dataset)} examples")
    print(f"  Max steps: {max_steps}")
    print(f"  Effective batch size: {batch_size * GRADIENT_ACCUMULATION_STEPS}")
    
    training_config = SFTConfig(
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        max_steps=max_steps,
        learning_rate=learning_rate,
        logging_steps=LOGGING_STEPS,
        optim="adamw_8bit",  # Memory-efficient optimizer
        seed=RANDOM_SEED,
        output_dir=output_dir,
        report_to="none"  # Disable external reporting
    )
    
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=training_config,
    )
    
    # Execute training
    training_result = trainer.train()
    
    print("\nTraining complete!")
    print(f"  Final loss: {training_result.training_loss:.4f}")
    print(f"  Training runtime: {training_result.metrics['train_runtime']:.2f}s")
    
    return model


def save_model(model, save_path: str = "finetuned_maritime_lm"):
    """
    Save the fine-tuned LoRA adapters.
    
    This saves only the LoRA adapter weights, not the full model,
    resulting in a much smaller file size (~200MB vs 4GB+).
    
    Args:
        model: The trained model with LoRA adapters.
        save_path: Directory path to save the adapter weights.
    """
    print(f"\nSaving model to {save_path}...")
    model.save_pretrained(save_path)
    print(f"Model saved successfully!")


# =============================================================================
# INFERENCE FUNCTIONS
# =============================================================================

def load_finetuned_model(adapter_path: str) -> tuple:
    """
    Load the fine-tuned model for inference.
    
    This function loads the base model and applies the trained LoRA adapters
    for inference on maritime domain questions.
    
    Args:
        adapter_path: Path to the saved LoRA adapter weights.
        
    Returns:
        Tuple of (model, tokenizer) ready for inference.
    """
    print("Loading fine-tuned model for inference...")
    
    # Load base model
    base_model, tokenizer = load_base_model()
    
    # Apply trained LoRA adapters
    print("Loading LoRA adapters...")
    model = PeftModel.from_pretrained(base_model, adapter_path)
    
    # Enable fast inference mode
    FastLanguageModel.for_inference(model)
    
    print("Model ready for inference!")
    
    return model, tokenizer


def ask_maritime_question(
    question: str,
    model,
    tokenizer,
    max_tokens: int = INFERENCE_MAX_TOKENS
) -> str:
    """
    Generate an answer to a maritime domain question.
    
    This function constructs a prompt with a system message, processes
    the user's question through the fine-tuned model, and extracts
    a clean response.
    
    Args:
        question: The maritime question to answer.
        model: The fine-tuned model for inference.
        tokenizer: The tokenizer for text processing.
        max_tokens: Maximum tokens to generate in response.
        
    Returns:
        Generated answer to the maritime question.
        
    Example:
        >>> answer = ask_maritime_question(
        ...     "What are the key maritime safety requirements?",
        ...     model, tokenizer
        ... )
        >>> print(answer)
    """
    # System prompt for maritime assistant behavior
    system_prompt = (
        "You are a helpful maritime assistant with expertise in ship equipment, "
        "safety protocols, and maritime operations. Provide clear and concise "
        "answers in a conversational style, avoiding bullet points unless "
        "specifically requested."
    )
    
    # Construct the full prompt
    full_prompt = f"{system_prompt}\n\nUser: {question}\nAssistant:"
    
    # Tokenize input
    inputs = tokenizer(
        full_prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1024
    ).to("cuda" if torch.cuda.is_available() else "cpu")
    
    # Generate response
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=INFERENCE_TEMPERATURE,
            do_sample=True,
            top_p=INFERENCE_TOP_P,
            top_k=INFERENCE_TOP_K,
            repetition_penalty=INFERENCE_REPETITION_PENALTY,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    
    # Decode and extract response
    full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Extract only the assistant's response
    assistant_tag = "Assistant:"
    tag_index = full_response.find(assistant_tag)
    
    if tag_index != -1:
        answer = full_response[tag_index + len(assistant_tag):].strip()
    else:
        answer = full_response.strip()
    
    return answer


def interactive_mode(model, tokenizer):
    """
    Run an interactive Q&A session with the maritime assistant.
    
    This function provides a command-line interface for testing
    the fine-tuned model with real-time questions.
    
    Args:
        model: The fine-tuned model.
        tokenizer: The tokenizer for the model.
    """
    print("\n" + "=" * 60)
    print("MARITIME LM - INTERACTIVE MODE")
    print("=" * 60)
    print("Ask questions about maritime operations, ship equipment,")
    print("safety protocols, and more. Type 'quit' to exit.\n")
    
    while True:
        user_question = input("Your question: ").strip()
        
        if user_question.lower() in ['quit', 'exit', 'q']:
            print("\nGoodbye! Safe sailing! ⚓")
            break
        
        if user_question:
            try:
                answer = ask_maritime_question(user_question, model, tokenizer)
                print(f"\n💡 Answer: {answer}\n")
                print("-" * 50)
            except Exception as error:
                print(f"Error generating response: {error}")
        else:
            print("Please enter a valid question.")


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """
    Main function to run the complete MaritimeLM pipeline.
    
    This function orchestrates the entire workflow:
    1. Load base model
    2. Configure LoRA
    3. Process PDF documents
    4. Train the model
    5. Save the fine-tuned model
    6. Run interactive inference
    
    Environment Variables:
        UNSLOTH_RETURN_LOGITS: Set to "1" for CCE compatibility
        
    Usage:
        $ python maritime_lm.py --mode train --data /path/to/pdfs
        $ python maritime_lm.py --mode inference --model /path/to/adapter
    """
    import argparse
    
    parser = argparse.ArgumentParser(
        description="MaritimeLM: Domain-Adapted LLM for Ship Equipment Intelligence"
    )
    parser.add_argument(
        "--mode",
        choices=["train", "inference"],
        default="inference",
        help="Operation mode: 'train' for fine-tuning, 'inference' for Q&A"
    )
    parser.add_argument(
        "--data",
        type=str,
        default="/content/drive/MyDrive/data",
        help="Path to directory containing maritime PDF documents"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="finetuned_maritime_lm",
        help="Path to saved LoRA adapter weights for inference"
    )
    
    args = parser.parse_args()
    
    # Set environment variable for Unsloth compatibility
    os.environ["UNSLOTH_RETURN_LOGITS"] = "1"
    
    if args.mode == "train":
        print("\n🚢 MaritimeLM Training Pipeline")
        print("=" * 60)
        
        # Step 1: Load model
        model, tokenizer = load_base_model()
        
        # Step 2: Configure LoRA
        model = configure_lora(model)
        
        # Step 3: Process documents
        texts = process_pdf_directory(args.data)
        dataset = create_training_dataset(texts)
        
        # Step 4: Train
        model = train_model(model, tokenizer, dataset)
        
        # Step 5: Save
        save_model(model, args.model)
        
        print("\n✅ Training complete!")
        
    elif args.mode == "inference":
        print("\n🚢 MaritimeLM Inference Mode")
        print("=" * 60)
        
        # Load fine-tuned model
        model, tokenizer = load_finetuned_model(args.model)
        
        # Run interactive session
        interactive_mode(model, tokenizer)


if __name__ == "__main__":
    main()
