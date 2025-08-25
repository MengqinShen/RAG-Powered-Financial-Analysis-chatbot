# Configuration file for Financial RAG System

# RAG System Configuration
RAG_CONFIG = {
    "data_folder": "data",
    "embedding_model": "all-MiniLM-L6-v2",  # Lightweight but effective model
    "max_documents": 10000,  # Maximum documents to process
    "chunk_size": 1000,  # Text chunk size for processing
    "similarity_threshold": 0.3,  # Minimum similarity score to show content
    "top_k_results": 5,  # Number of top results to return
}

# Document Processing Configuration
DOC_PROCESSING = {
    "supported_formats": [".html", ".htm"],
    "encoding": "utf-8",
    "max_file_size_mb": 10,  # Maximum file size to process
    "extract_tables": True,  # Whether to extract table data
    "extract_text": True,  # Whether to extract text content
}

# Chatbot Configuration
CHATBOT_CONFIG = {
    "max_response_length": 2000,
    "enable_source_citations": True,
    "show_confidence_scores": True,
    "enable_follow_up_questions": True,
}

# Language Support
SUPPORTED_LANGUAGES = {
    "English": {
        "code": "en",
        "name": "English",
        "flag": "🇺🇸"
    },
    "中文": {
        "code": "zh",
        "name": "中文",
        "flag": "🇨🇳"
    },
    "हिंदी": {
        "code": "hi",
        "name": "हिंदी",
        "flag": "🇮🇳"
    }
}

# Financial Document Types
DOCUMENT_TYPES = {
    "income_statement": {
        "English": "Income Statement",
        "中文": "利润表",
        "हिंदी": "आय विवरण"
    },
    "balance_sheet": {
        "English": "Balance Sheet",
        "中文": "资产负债表",
        "हिंदी": "बैलेंस शीट"
    },
    "cash_flow": {
        "English": "Cash Flow Statement",
        "中文": "现金流量表",
        "हिंदी": "नकदी प्रवाह विवरण"
    },
    "notes": {
        "English": "Notes to Financial Statements",
        "中文": "财务报表附注",
        "हिंदी": "वित्तीय विवरणों के नोट्स"
    },
    "others": {
        "English": "Other Financial Documents",
        "中文": "其他财务文件",
        "हिंदी": "अन्य वित्तीय दस्तावेज"
    }
}

# Example Questions by Language
EXAMPLE_QUESTIONS = {
    "English": [
        "What are the revenue trends for company 18460658?",
        "Show me balance sheet information for company 18563939",
        "What does the cash flow statement reveal about company 18646808?",
        "Compare the financial performance between different companies",
        "What are the key financial metrics in the documents?"
    ],
    "中文": [
        "公司18460658的收入趋势如何？",
        "显示公司18563939的资产负债表信息",
        "现金流量表揭示了公司18646808的什么信息？",
        "比较不同公司之间的财务表现",
        "文档中的关键财务指标是什么？"
    ],
    "हिंदी": [
        "कंपनी 18460658 के लिए राजस्व प्रवृत्तियां क्या हैं?",
        "कंपनी 18563939 के लिए बैलेंस शीट जानकारी दिखाएं",
        "नकदी प्रवाह विवरण कंपनी 18646808 के बारे में क्या बताता है?",
        "विभिन्न कंपनियों के बीच वित्तीय प्रदर्शन की तुलना करें",
        "दस्तावेजों में प्रमुख वित्तीय मेट्रिक्स क्या हैं?"
    ]
} 