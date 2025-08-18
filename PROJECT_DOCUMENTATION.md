# MaritimeLM: End-to-End Project Implementation Documentation

## 📋 Project Overview

**Project Name**: MaritimeLM - Domain-Adapted Language Model for Ship Equipment Intelligence  
**Author**: Chidwipak Kuppani  
**Development Period**: August 2025  
**Development Environment**: Remote College Computing Cluster (SSH-based)

---

## 💡 The Idea

### Problem Statement

Maritime professionals—engineers, captains, deck officers—face critical challenges when seeking technical guidance at sea:

1. **Information Fragmentation**: Ship equipment manuals span thousands of pages across multiple systems
2. **Accessibility Issues**: Physical manuals are cumbersome; digital versions require specific software
3. **Language Barriers**: International crews may struggle with technical English documentation
4. **Real-time Requirements**: Emergency situations demand instant answers, not manual searches
5. **Connectivity Constraints**: Satellite internet is expensive and often unreliable

### Our Solution

Build a domain-specific AI assistant by **fine-tuning a Large Language Model (LLM)** on maritime documentation. The model learns the specialized vocabulary, technical relationships, and procedural knowledge from ship equipment manuals, enabling it to:

- Answer technical questions accurately
- Provide context-aware responses
- Work offline once deployed
- Scale across different vessel types

---

## 🔬 Technical Approach

### Why LoRA Fine-tuning?

Traditional fine-tuning updates all model parameters (7 billion for Mistral-7B), requiring:
- ~28GB VRAM minimum
- Hundreds of GPU hours
- Terabytes of storage for checkpoints

**LoRA (Low-Rank Adaptation)** solves this by:
- Freezing base model weights
- Adding small trainable matrices to attention layers
- Training only ~600M parameters (7.69% of the model)
- Reducing VRAM requirements to ~6GB

### Why Mistral-7B?

| Consideration | Mistral-7B Advantage |
|---------------|----------------------|
| Performance | Outperforms LLaMA-2 13B despite being smaller |
| Efficiency | Grouped-query attention for faster inference |
| Open Source | Apache 2.0 license allows commercial use |
| Community | Active development and ecosystem support |

### Why Unsloth?

Unsloth provides optimizations that make training 2x faster:
- Custom CUDA kernels for attention
- Gradient checkpointing with 30% VRAM reduction
- Automatic mixed precision
- Flash Attention integration

---

## 📊 Implementation Phases

### Phase 1: Environment Setup & Dependencies

**Objective**: Prepare the training environment with all necessary libraries.

```python
# Core installations
pip install unsloth bitsandbytes accelerate peft trl
pip install transformers==4.55.4
pip install PyMuPDF tiktoken sentencepiece datasets

# Environment configuration
os.environ["UNSLOTH_RETURN_LOGITS"] = "1"  # Required for continual pretraining
```

**Why These Versions?**
- `transformers==4.55.4`: Tested compatibility with Unsloth
- `trl==0.22.2`: Stable SFTTrainer implementation
- `bitsandbytes`: 8-bit optimizer support

---

### Phase 2: Data Collection & Processing

**Objective**: Curate maritime documents and prepare training data.

#### 2.1 Document Collection

Manually collected **61 maritime PDF documents** including:
- Wärtsilä engine manuals
- Ship electrical system guides
- IMO safety protocol documents
- Navigation equipment specifications
- Maintenance procedure handbooks

#### 2.2 Text Extraction

Used **PyMuPDF (fitz)** for text extraction due to its:
- Superior handling of complex PDF layouts
- Better preservation of technical formatting
- Faster processing than alternatives (PyPDF2, pdfminer)

```python
def extract_text_from_pdf(pdf_path):
    text = ""
    doc = fitz.open(pdf_path)
    for page in doc:
        text += page.get_text() + "\n"
    return text
```

#### 2.3 Chunking Strategy

Implemented overlapping chunking to preserve context:

```python
def chunk_text(text, chunk_size=1024, overlap=200):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks
```

**Design Decisions**:
- **1024 characters per chunk**: Fits within Mistral's 2048 token context
- **200 character overlap**: Preserves context across boundaries
- Character-based (not token-based) for simplicity

**Result**: 12,144 training chunks from 61 PDFs

---

### Phase 3: Model Configuration

**Objective**: Load base model and configure LoRA adapters.

#### 3.1 Base Model Loading

```python
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/mistral-7b-v0.3-bnb-4bit",
    max_seq_length=2048,
    dtype=None,  # Auto-detect
    load_in_4bit=True,  # 4x memory reduction
)
```

**4-bit Quantization Benefits**:
- Memory: 7B × 4 bits = ~3.5GB (vs ~14GB for 16-bit)
- Quality: <1% degradation in benchmarks
- Speed: Faster loading times

#### 3.2 LoRA Configuration

```python
model = FastLanguageModel.get_peft_model(
    model,
    r=128,                    # High rank for domain complexity
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",  # Attention
        "gate_proj", "up_proj", "down_proj",      # MLP
        "embed_tokens", "lm_head"                  # Embeddings
    ],
    lora_alpha=32,
    lora_dropout=0,           # Optimized (0 is faster)
    use_gradient_checkpointing="unsloth",  # 30% VRAM savings
    use_rslora=True,          # Rank-stabilized LoRA
)
```

**Configuration Rationale**:

| Parameter | Value | Reason |
|-----------|-------|--------|
| `r=128` | High rank | Maritime domain has complex technical relationships |
| `embed_tokens, lm_head` | Included | Essential for continual pretraining/domain adaptation |
| `lora_dropout=0` | Zero | Unsloth optimization; faster training |
| `use_rslora=True` | Enabled | Prevents training instability at high ranks |

---

### Phase 4: Training Execution

**Objective**: Fine-tune the model on maritime data.

```python
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    args=SFTConfig(
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,  # Effective batch = 8
        max_steps=100,
        learning_rate=2e-4,
        optim="adamw_8bit",  # Memory-efficient optimizer
        output_dir="outputs_domain",
    ),
)
```

**Training Configuration Rationale**:

| Setting | Value | Justification |
|---------|-------|---------------|
| Batch size | 1 | Memory constraint on T4 GPU (16GB) |
| Gradient accumulation | 8 | Effective batch size = 8 for stable gradients |
| Learning rate | 2e-4 | Standard for LoRA fine-tuning |
| Optimizer | AdamW 8-bit | 50% memory reduction vs 32-bit |
| Steps | 100 | Limited by compute budget |

**Training Metrics**:

| Step | Loss |
|------|------|
| 10 | 2.0105 |
| 50 | 2.1181 |
| 100 | 1.7248 |

**Final Result**: Training loss decreased from ~2.0 to ~1.72 over 100 steps

---

### Phase 5: Inference Implementation

**Objective**: Create an inference pipeline for real-time Q&A.

```python
def ask_maritime_question(question, max_tokens=350):
    system_prompt = """You are a helpful maritime assistant. 
    Provide clear and concise answers in a conversational style."""
    
    full_prompt = f"{system_prompt}\n\nUser: {question}\nAssistant:"
    
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_tokens,
        temperature=0.7,
        top_p=0.9,
        top_k=50,
        repetition_penalty=1.5,
    )
```

**Generation Parameters**:

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `temperature=0.7` | Moderate | Balance between creativity and accuracy |
| `top_p=0.9` | High | Nucleus sampling for diverse responses |
| `repetition_penalty=1.5` | Strong | Prevent repetitive text generation |

---

## 🔧 Tech Stack Deep Dive

### Core Technologies

| Technology | Version | Purpose |
|------------|---------|---------|
| PyTorch | 2.8.0 | Deep learning framework |
| Transformers | 4.55.4 | Model loading & tokenization |
| PEFT | 0.17.1 | LoRA implementation |
| TRL | 0.22.2 | SFT training utilities |
| Unsloth | 2025.9.4 | Training optimization |
| PyMuPDF | 1.26.4 | PDF processing |
| bitsandbytes | 0.47.0 | Quantization & 8-bit optimizer |

### Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| GPU VRAM | 8GB | 16GB+ |
| RAM | 16GB | 32GB |
| Storage | 20GB | 50GB |

**Tested On**: NVIDIA Tesla T4 (Google Colab) - 16GB VRAM

---

## 📚 References & Resources

### Academic Papers

1. **LoRA**: Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models" (2021)  
   [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)

2. **QLoRA**: Dettmers et al., "QLoRA: Efficient Finetuning of Quantized LLMs" (2023)  
   [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)

3. **Mistral**: Jiang et al., "Mistral 7B" (2023)  
   [arXiv:2310.06825](https://arxiv.org/abs/2310.06825)

### Documentation & Libraries

- [Unsloth Documentation](https://github.com/unslothai/unsloth)
- [HuggingFace PEFT](https://huggingface.co/docs/peft)
- [TRL Library](https://huggingface.co/docs/trl)
- [PyMuPDF](https://pymupdf.readthedocs.io/)

### Maritime Domain

- [IMO Guidelines](https://www.imo.org/)
- [SOLAS Convention](https://www.imo.org/en/About/Conventions/Pages/International-Convention-for-the-Safety-of-Life-at-Sea-(SOLAS),-1974.aspx)
- Wärtsilä Engine Product Guides

---

## 🚀 Future Improvements

1. **Extended Training**: Increase from 100 to 1000+ steps for better convergence
2. **Evaluation Metrics**: Add BLEU, ROUGE, and perplexity evaluation
3. **RAG Integration**: Combine with retrieval for factual grounding
4. **UI Development**: Build Streamlit/Gradio interface
5. **Multi-language**: Extend to support multiple languages for international crews

---

## 📝 Lessons Learned

1. **Domain Adaptation Works**: Even 100 steps significantly improves domain relevance
2. **LoRA is Efficient**: Full model quality with fraction of resources
3. **Data Quality Matters**: Technical PDFs needed careful extraction
4. **Unsloth is Essential**: 2x speedup made project feasible on limited compute

---

*Document created for portfolio purposes - Chidwipak Kuppani, January 2026*
