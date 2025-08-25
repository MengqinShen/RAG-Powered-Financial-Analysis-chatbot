# Financial RAG System Documentation

The Financial RAG (Retrieval-Augmented Generation) System is a production-ready document analysis platform that combines semantic search with Large Language Models (LLMs) to provide intelligent financial insights from HTML financial documents.

**Key Features:**
-  **Hybrid Search**: Combines semantic and keyword-based retrieval
-  **Multilingual Support**: English, Chinese, and Hindi
-  **LLM Integration**: OpenAI GPT and Google Gemini support
-  **Financial Document Processing**: Income statements, balance sheets, cash flow, notes
-  **Intelligent Caching**: Persistent embeddings with automatic invalidation
-  **Configurable Search**: Adjustable semantic vs. keyword weights

---

##  Architecture

### **System Architecture Overview**

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Data Layer    │    │ Retrieval Layer  │    │  Serving Layer  │
│                 │    │                  │    │                 │
│  HTML Files     │───▶│  Hybrid Search   │───▶│  Streamlit UI   │
│  Financial      │    │  Embeddings      │    │  LLM Client     │
│  Documents      │    │  BM25 Index      │    │  Chatbot        │
│                 │    │                  │    │                 │
└─────────────────┘    └──────────────────┘    └─────────────────┘
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Processing    │    │   Caching &      │    │   Response      │
│                 │    │   Persistence    │    │                 │
│    Text         │    │    Embeddings    │    │    Context      │
│    Extraction   │    │    Cache Info    │    │    Preparation  │
│    Metadata     │    │    Auto-         │    │    LLM          │
│    Generation   │    │    Invalidation  │    │    Generation   │
└─────────────────┘    └──────────────────┘    └─────────────────┘
```

### **Data Flow Architecture**

```
1. Document Ingestion
   ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
   │ HTML Files  │───▶│ Beautiful   │───▶│ Clean Text  │
   │ (Financial) │    │   Soup      │    │ + Metadata  │
   └─────────────┘    │ Parser      │    └─────────────┘

2. Embedding Generation
   ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
   │ Clean Text  │───▶│ Sentence    │───▶│ Vector      │
   │ + Metadata  │    │Transformers │    │Embeddings   │
   └─────────────┘    │ Model       │    └─────────────┘

3. Hybrid Search
   ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
   │ User Query  │───▶│ Dual Search │───▶│ Ranked      │
   │             │    │ (Semantic + │    │ Results     │
   │             │    │  Keyword)   │    │             │
   └─────────────┘    └─────────────┘    └─────────────┘

4. LLM Generation
   ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
   │ Ranked      │───▶│ Context     │───▶│ LLM         │
   │ Results     │    │ Preparation │    │ Response    │
   └─────────────┘    └─────────────┘    └─────────────┘
```

### **Component Architecture**

#### **Core Components**
- **`FinancialRAGSystem`**: Main orchestrator for document processing and search
- **`HybridRAGChatbot`**: Combines RAG retrieval with LLM generation
- **`LLMClient`**: Manages multiple LLM providers (OpenAI, Gemini)
- **`DocumentProcessor`**: Handles HTML parsing and text extraction

---

#### **Issue: Cache Corruption**

**What Happened:**
- Embedding cache file (`financial_embeddings.pkl`) became corrupted
- System fell back to regenerating all embeddings


#### **Issue: "LLM responses too generic"**
**Symptoms**: AI gives vague answers instead of specific financial data  
**Cause**: Insufficient context or poor prompt engineering  
