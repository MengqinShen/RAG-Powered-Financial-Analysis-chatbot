import re
from typing import List, Dict, Any
from rag_system import FinancialRAGSystem

class MultilingualFinancialChatbot:
    def __init__(self, rag_system: FinancialRAGSystem):
        """
        Initialize the multilingual financial chatbot
        
        Args:
            rag_system: Initialized FinancialRAGSystem instance
        """
        self.rag_system = rag_system
        
        # Language-specific prompts and responses
        self.language_configs = {
            "English": {
                "greeting": "Hello! I'm your financial analysis assistant. I can help you analyze financial documents, answer questions about companies, and provide insights from your financial data. How can I help you today?",
                "no_results": "I couldn't find specific information about that in the financial documents. Could you please rephrase your question or ask about a different aspect?",
                "searching": "Let me search through the financial documents to find relevant information...",
                "found_documents": "I found some relevant financial documents. Here's what I discovered:",
                "company_info": "Based on the financial documents, here's information about the company:",
                "financial_metrics": "Here are the key financial metrics I found:",
                "document_summary": "Document Summary:",
                "similarity_score": "Relevance Score:",
                "help_prompt": "I can help you with:\n- Company financial analysis\n- Document searches\n- Financial metrics comparison\n- Risk assessment\n- Trend analysis\n\nTry asking questions like:\n- 'What are the revenue trends for company X?'\n- 'Show me balance sheet information'\n- 'Compare cash flow between companies'"
            },
            "中文": {
                "greeting": "您好！我是您的财务分析助手。我可以帮助您分析财务文件、回答公司相关问题，并从您的财务数据中提供见解。今天我能为您做些什么？",
                "no_results": "我在财务文件中找不到关于这个的具体信息。您能否重新表述您的问题或询问其他方面？",
                "searching": "让我搜索财务文件以找到相关信息...",
                "found_documents": "我找到了一些相关的财务文件。以下是我发现的：",
                "company_info": "根据财务文件，以下是关于该公司的信息：",
                "financial_metrics": "以下是我发现的关键财务指标：",
                "document_summary": "文件摘要：",
                "similarity_score": "相关性评分：",
                "help_prompt": "我可以帮助您：\n- 公司财务分析\n- 文件搜索\n- 财务指标比较\n- 风险评估\n- 趋势分析\n\n尝试询问如下问题：\n- '公司X的收入趋势如何？'\n- '显示资产负债表信息'\n- '比较公司间的现金流'"
            },
            "हिंदी": {
                "greeting": "नमस्ते! मैं आपका वित्तीय विश्लेषण सहायक हूं। मैं आपको वित्तीय दस्तावेजों का विश्लेषण करने, कंपनियों के बारे में प्रश्नों का उत्तर देने और आपके वित्तीय डेटा से अंतर्दृष्टि प्रदान करने में मदद कर सकता हूं। आज मैं आपकी कैसे मदद कर सकता हूं?",
                "no_results": "मुझे वित्तीय दस्तावेजों में उसके बारे में विशिष्ट जानकारी नहीं मिली। क्या आप कृपया अपना प्रश्न पुनः बता सकते हैं या किसी अन्य पहलू के बारे में पूछ सकते हैं?",
                "searching": "मुझे प्रासंगिक जानकारी खोजने के लिए वित्तीय दस्तावेजों में खोजने दें...",
                "found_documents": "मुझे कुछ प्रासंगिक वित्तीय दस्तावेज मिले। यहाँ मैंने क्या खोजा है:",
                "company_info": "वित्तीय दस्तावेजों के आधार पर, यहाँ कंपनी के बारे में जानकारी है:",
                "financial_metrics": "यहाँ मैंने पाए गए प्रमुख वित्तीय मेट्रिक्स हैं:",
                "document_summary": "दस्तावेज सारांश:",
                "similarity_score": "प्रासंगिकता स्कोर:",
                "help_prompt": "मैं आपकी मदद कर सकता हूं:\n- कंपनी वित्तीय विश्लेषण\n- दस्तावेज खोज\n- वित्तीय मेट्रिक्स तुलना\n- जोखिम मूल्यांकन\n- प्रवृत्ति विश्लेषण\n\nइस तरह के प्रश्न पूछने का प्रयास करें:\n- 'कंपनी X के लिए राजस्व प्रवृत्तियां क्या हैं?'\n- 'बैलेंस शीट जानकारी दिखाएं'\n- 'कंपनियों के बीच नकदी प्रवाह की तुलना करें'"
            }
        }
        
        # Common financial terms in multiple languages
        self.financial_terms = {
            "English": {
                "revenue": ["revenue", "sales", "income", "top line"],
                "profit": ["profit", "net income", "earnings", "bottom line"],
                "assets": ["assets", "total assets", "balance sheet"],
                "liabilities": ["liabilities", "debt", "obligations"],
                "cash_flow": ["cash flow", "operating cash", "cash from operations"],
                "balance_sheet": ["balance sheet", "financial position", "assets and liabilities"],
                "income_statement": ["income statement", "profit and loss", "p&l"],
                "cash_flow_statement": ["cash flow statement", "cash flow", "cash movements"]
            },
            "中文": {
                "revenue": ["收入", "营收", "销售额", "营业收入"],
                "profit": ["利润", "净利润", "收益", "净收入"],
                "assets": ["资产", "总资产", "资产负债表"],
                "liabilities": ["负债", "债务", "义务"],
                "cash_flow": ["现金流", "经营现金流", "经营活动现金"],
                "balance_sheet": ["资产负债表", "财务状况", "资产和负债"],
                "income_statement": ["利润表", "损益表", "收入表"],
                "cash_flow_statement": ["现金流量表", "现金流", "现金变动"]
            },
            "हिंदी": {
                "revenue": ["राजस्व", "बिक्री", "आय", "शीर्ष पंक्ति"],
                "profit": ["लाभ", "शुद्ध आय", "कमाई", "नीचे की पंक्ति"],
                "assets": ["संपत्ति", "कुल संपत्ति", "बैलेंस शीट"],
                "liabilities": ["देनदारी", "ऋण", "दायित्व"],
                "cash_flow": ["नकदी प्रवाह", "कार्यशील नकदी", "कार्यों से नकदी"],
                "balance_sheet": ["बैलेंस शीट", "वित्तीय स्थिति", "संपत्ति और देनदारी"],
                "income_statement": ["आय विवरण", "लाभ और हानि", "पी&एल"],
                "cash_flow_statement": ["नकदी प्रवाह विवरण", "नकदी प्रवाह", "नकदी आवाजाही"]
            }
        }
    
    def get_response(self, user_input: str, language: str = "English") -> str:
        """
        Generate a response to user input in the specified language
        
        Args:
            user_input: User's question or input
            language: Language for the response (English, 中文, हिंदी)
        
        Returns:
            Response in the specified language
        """
        if language not in self.language_configs:
            language = "English"
        
        config = self.language_configs[language]
        
        # Handle special commands
        if self._is_help_request(user_input, language):
            return config["help_prompt"]
        
        if self._is_greeting(user_input, language):
            return config["greeting"]
        
        # Search for relevant documents
        search_results = self.rag_system.search_documents(user_input, top_k=3)
        
        if not search_results:
            return config["no_results"]
        
        # Generate response based on search results
        response = self._generate_contextual_response(search_results, user_input, language)
        
        return response
    
    def _is_help_request(self, user_input: str, language: str) -> bool:
        """Check if user is asking for help"""
        help_keywords = {
            "English": ["help", "what can you do", "how to use", "guide"],
            "中文": ["帮助", "你能做什么", "如何使用", "指南"],
            "हिंदी": ["मदद", "आप क्या कर सकते हैं", "कैसे उपयोग करें", "गाइड"]
        }
        
        keywords = help_keywords.get(language, help_keywords["English"])
        return any(keyword.lower() in user_input.lower() for keyword in keywords)
    
    def _is_greeting(self, user_input: str, language: str) -> bool:
        """Check if user is greeting"""
        greeting_keywords = {
            "English": ["hello", "hi", "hey", "good morning", "good afternoon"],
            "中文": ["你好", "您好", "早上好", "下午好", "晚上好"],
            "हिंदी": ["नमस्ते", "हैलो", "सुप्रभात", "शुभ दोपहर", "शुभ संध्या"]
        }
        
        keywords = greeting_keywords.get(language, greeting_keywords["English"])
        return any(keyword.lower() in user_input.lower() for keyword in keywords)
    
    def _generate_contextual_response(self, search_results: List[Dict], user_input: str, language: str) -> str:
        """Generate a contextual response based on search results"""
        config = self.language_configs[language]
        
        # Analyze the type of question
        question_type = self._classify_question(user_input, language)
        
        # Start building response
        response_parts = [config["found_documents"]]
        
        # Add relevant document information
        for i, result in enumerate(search_results[:3]):
            doc = result['document']
            score = result['similarity_score']
            
            # Format company ID and document type
            company_id = doc['company_id']
            doc_type = doc['type'].replace('_', ' ').title()
            
            # Get language-specific document type
            if language in self.rag_system.language_mappings:
                doc_type = self.rag_system.language_mappings[language].get(doc['type'], doc_type)
            
            response_parts.append(f"\n{config['document_summary']}")
            response_parts.append(f"• Company ID: {company_id}")
            response_parts.append(f"• Document Type: {doc_type}")
            response_parts.append(f"• {config['similarity_score']}: {score:.2f}")
            
            # Add content preview if it's relevant
            if score > 0.3:  # Only show content for highly relevant results
                preview = result['content_preview']
                if len(preview) > 100:
                    preview = preview[:100] + "..."
                response_parts.append(f"• Content Preview: {preview}")
        
        # Add contextual analysis based on question type
        if question_type == "financial_metrics":
            response_parts.append(f"\n{config['financial_metrics']}")
            response_parts.append("Based on the documents, I can see various financial indicators. Would you like me to analyze specific metrics or compare different companies?")
        
        elif question_type == "company_analysis":
            response_parts.append(f"\n{config['company_info']}")
            response_parts.append("The documents show financial performance across different periods. I can help you analyze trends or compare with other companies.")
        
        elif question_type == "document_search":
            response_parts.append("\nThese documents contain the most relevant information for your query. Would you like me to search for more specific details or analyze particular aspects?")
        
        return "\n".join(response_parts)
    
    def _classify_question(self, user_input: str, language: str) -> str:
        """Classify the type of question being asked"""
        input_lower = user_input.lower()
        
        # Check for financial metrics
        metrics_keywords = self.financial_terms[language]["revenue"] + self.financial_terms[language]["profit"]
        if any(keyword in input_lower for keyword in metrics_keywords):
            return "financial_metrics"
        
        # Check for company analysis
        company_keywords = ["company", "firm", "business", "organization"]
        if any(keyword in input_lower for keyword in company_keywords):
            return "company_analysis"
        
        # Default to document search
        return "document_search"
    
    def get_system_status(self, language: str = "English") -> str:
        """Get system status and statistics"""
        config = self.language_configs[language]
        
        summary = self.rag_system.get_financial_summary()
        companies = self.rag_system.get_available_companies()
        doc_types = self.rag_system.get_available_document_types()
        
        status_parts = ["System Status:"]
        status_parts.append(f"• Total Documents: {summary['total_documents']}")
        status_parts.append(f"• Available Companies: {len(companies)}")
        status_parts.append(f"• Document Types: {', '.join(doc_types)}")
        
        if companies:
            status_parts.append(f"• Sample Companies: {', '.join(companies[:5])}")
        
        return "\n".join(status_parts)
    
    def search_by_company(self, company_id: str, language: str = "English") -> str:
        """Search for documents related to a specific company"""
        config = self.language_configs[language]
        
        summary = self.rag_system.get_financial_summary(company_id=company_id)
        
        if summary['total_documents'] == 0:
            return f"No documents found for company {company_id}"
        
        response_parts = [f"Company {company_id} Analysis:"]
        response_parts.append(f"• Total Documents: {summary['total_documents']}")
        
        # Document type breakdown
        for doc_type, count in summary['document_types'].items():
            if language in self.rag_system.language_mappings:
                display_type = self.rag_system.language_mappings[language].get(doc_type, doc_type)
            else:
                display_type = doc_type.replace('_', ' ').title()
            response_parts.append(f"• {display_type}: {count}")
        
        return "\n".join(response_parts) 