# 🚢 MaritimeLM: Domain-Adapted Language Model for Ship Equipment Intelligence

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org)
[![Transformers](https://img.shields.io/badge/🤗%20Transformers-4.55+-yellow.svg)](https://huggingface.co/transformers)
[![Unsloth](https://img.shields.io/badge/Unsloth-Fast%20Training-green.svg)](https://github.com/unslothai/unsloth)
[![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

> **"Transforming maritime expertise into AI-powered intelligence - Making ship equipment knowledge accessible to everyone, everywhere."**

---

## 📋 Repository Note

> **Important**: This project was developed in **August 2025** on a remote college computing system (SSH-based cluster). It is being pushed to GitHub now for portfolio purposes as I am applying for research internships. The project demonstrates practical experience with LLM fine-tuning, LoRA, and domain adaptation techniques.

---

## 👤 Author

**Chidwipak Kuppani**  
📧 Contact: [GitHub Profile](https://github.com/chidwipak)

---

## 🌊 The Maritime Challenge: Why This Matters

### The Problem We're Solving

Imagine you're a marine engineer on a cargo ship in the middle of the Pacific Ocean. Your main engine starts showing unusual symptoms, and you need immediate, expert guidance. Traditional solutions involve:

- 📞 **Expensive satellite calls** to shore-based experts ($5-15 per minute)
- 📚 **Massive technical manuals** scattered across different systems
- ⏰ **Time-critical decisions** with limited expert availability
- 🌍 **Language barriers** in international waters
- 💰 **Costly downtime** that can reach $50,000+ per day

### Our Revolutionary Solution

**MaritimeLM** is an intelligent assistant that brings decades of maritime expertise directly to your fingertips. Using cutting-edge LoRA (Low-Rank Adaptation) fine-tuning on Mistral-7B, our system provides:

✅ **Instant Expert Guidance** - Get immediate answers to complex maritime questions  
✅ **24/7 Availability** - No more waiting for shore-based experts  
✅ **Cost-Effective** - Eliminate expensive consultation calls  
✅ **Comprehensive Knowledge** - Covering ship equipment, safety, operations, and more  
✅ **Offline Capability** - Works even in remote maritime locations  

---

## 🏗️ Architecture Overview

```mermaid
graph TD
    A[Maritime PDF Documents] --> B[Text Extraction with PyMuPDF]
    B --> C[Intelligent Chunking Strategy]
    C --> D[Dataset Creation]
    D --> E[Mistral-7B Base Model]
    E --> F[LoRA Fine-tuning with Unsloth]
    F --> G[MaritimeLM Assistant]
    G --> H[Real-time Q&A Interface]
    
    style A fill:#e1f5fe
    style G fill:#4caf50,color:#fff
    style H fill:#2196f3,color:#fff
```

---

## 🎯 Key Features & Technical Specifications

| Feature | Specification |
|---------|---------------|
| **Base Model** | Mistral-7B-v0.3 (4-bit quantized) |
| **Fine-tuning Method** | LoRA with rank=128 |
| **Context Length** | 2048 tokens |
| **Training Efficiency** | 30% less VRAM with Unsloth |
| **Memory Optimization** | 4-bit quantization + gradient checkpointing |
| **Training Data** | 61 Maritime PDFs (~12,144 chunks) |

### What Makes This Special

1. **Domain-Specific Intelligence**: Model specifically trained on maritime documentation
2. **Memory Efficient**: Advanced quantization and LoRA for modest hardware
3. **Production Ready**: Includes proper error handling and inference optimization
4. **Extensible**: Easy to retrain with new maritime documents

---

## 📊 Dataset

### The Data Challenge

Maritime knowledge is often scattered across proprietary manuals, locked behind industry paywalls, or available only in physical formats. We manually curated a comprehensive dataset including:

📋 **Ship Equipment Manuals** | ⚡ **Electrical System Guides** | 🔧 **Maintenance Procedures**  
🛡️ **Safety Protocols** | 📐 **Engineering Specifications** | 🌊 **Navigation Guidelines**

### Access the Dataset

🔗 **[Download Maritime Dataset](https://drive.google.com/drive/folders/1bHt2VhwGEttaUwLXpl-Vg6fzURzLDcDH?usp=sharing)**

---

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended: 8GB+ VRAM)
- Google Colab Pro (alternative)

### Installation

```bash
# Clone the repository
git clone https://github.com/chidwipak/MaritimeLM-Ship-Equipment-Assistant.git
cd MaritimeLM-Ship-Equipment-Assistant

# Install dependencies
pip install -r requirements.txt
```

### Training

```python
python maritime_lm.py --mode train --data /path/to/maritime/pdfs
```

### Inference

```python
python maritime_lm.py --mode inference --model finetuned_maritime_lm
```

---

## 📈 Training Results

| Metric | Value |
|--------|-------|
| **Training Steps** | 100 |
| **Final Loss** | ~1.72 |
| **Training Time** | ~27 minutes (T4 GPU) |
| **Dataset** | 12,144 chunks from 61 PDFs |
| **Trainable Parameters** | 604M / 7.85B (7.69%) |

---

## 🛠️ Project Structure

```
MaritimeLM-Ship-Equipment-Assistant/
├── maritime_lm.py           # Main Python script (modular implementation)
├── ship.ipynb               # Original Jupyter notebook
├── README.md                # This file
├── PROJECT_DOCUMENTATION.md # Detailed implementation guide
├── requirements.txt         # Python dependencies
└── .gitignore               # Git ignore rules
```

---

## 🧪 Example Usage

```python
from maritime_lm import load_finetuned_model, ask_maritime_question

# Load the model
model, tokenizer = load_finetuned_model("finetuned_maritime_lm")

# Ask a question
answer = ask_maritime_question(
    "What should I do if the main engine cooling system fails?",
    model, tokenizer
)
print(answer)
```

---

## 📚 Tech Stack

- **[Mistral-7B](https://huggingface.co/mistralai/Mistral-7B-v0.3)** - State-of-the-art open LLM
- **[Unsloth](https://github.com/unslothai/unsloth)** - 2x faster LLM training
- **[LoRA/PEFT](https://github.com/huggingface/peft)** - Parameter-efficient fine-tuning
- **[PyMuPDF](https://pymupdf.readthedocs.io/)** - PDF text extraction
- **[HuggingFace TRL](https://github.com/huggingface/trl)** - Training library

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- **Unsloth Team** for the incredible optimization framework
- **HuggingFace** for the transformers ecosystem  
- **Mistral AI** for the excellent base model
- **Maritime Industry Professionals** who provided domain expertise

---

<div align="center">

**⚓ MaritimeLM - Sailing into the Future of Maritime AI ⚓**

*"The sea, once it casts its spell, holds one in its net of wonder forever." - Jacques Cousteau*

</div>
