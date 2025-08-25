import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import json
from datetime import datetime, timedelta
import time
import os
from rag_system import FinancialRAGSystem
from multilingual_chatbot import MultilingualFinancialChatbot

# LLM Integration imports
try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

# LLM Configuration
LLM_CONFIG = {
    "openai": {
        "model": "gpt-3.5-turbo",
        "max_tokens": 1000,
        "temperature": 0.7
    },
    "gemini": {
        "model": "gemini-1.5-flash",
        "max_tokens": 1000,
        "temperature": 0.7
    }
}


class LLMClient:
    """Base class for LLM clients"""
    
    def __init__(self, provider="openai"):
        self.provider = provider
        self.client = None
        self.initialize_client()
    
    def initialize_client(self):
        """Initialize the LLM client"""
        if self.provider == "openai" and OPENAI_AVAILABLE:
            api_key = st.secrets.get("openai_api_key", os.getenv("OPENAI_API_KEY"))
            if api_key:
                openai.api_key = api_key
                self.client = openai
            else:
                st.warning("OpenAI API key not found. Please set OPENAI_API_KEY environment variable.")

        elif self.provider == "gemini" and GEMINI_AVAILABLE:
            api_key = st.secrets.get("gemini_api_key", os.getenv("GEMINI_API_KEY"))
            if api_key:
                genai.configure(api_key=api_key)
                self.client = genai
            else:
                st.warning("Gemini API key not found. Please set GEMINI_API_KEY environment variable.")

    def generate_response(self, prompt, language="English"):
        """Generate response using the LLM"""
        if not self.client:
            return None, "LLM client not available"
        
        try:
            if self.provider == "openai":
                response = self.client.ChatCompletion.create(
                    model=LLM_CONFIG["openai"]["model"],
                    messages=[
                        {"role": "system", "content": f"You are a financial analysis expert. Respond in {language}."},
                        {"role": "user", "content": prompt}
                    ],
                    max_tokens=LLM_CONFIG["openai"]["max_tokens"],
                    temperature=LLM_CONFIG["openai"]["temperature"]
                )
                return response.choices[0].message.content, None
            
            elif self.provider == "gemini":
                model = genai.GenerativeModel(LLM_CONFIG["gemini"]["model"])
                response = model.generate_content(
                    f"You are a financial analysis expert. Respond in {language}.\n\nUser question: {prompt}",
                    generation_config=genai.types.GenerationConfig(
                        temperature=LLM_CONFIG["gemini"]["temperature"],
                        max_output_tokens=LLM_CONFIG["gemini"]["max_tokens"]
                    )
                )
                return response.text, None
        
        except Exception as e:
            return None, f"Error generating LLM response: {str(e)}"


class HybridRAGChatbot:
    """Enhanced chatbot that combines RAG retrieval with LLM generation"""
    
    def __init__(self, rag_system, llm_client):
        self.rag_system = rag_system
        self.llm_client = llm_client
        
        # Language-specific system prompts
        self.system_prompts = {
            "English": """You are an expert financial analyst assistant. You have access to financial documents and can provide detailed, insightful analysis. 

CRITICAL INSTRUCTIONS FOR FINANCIAL METRICS:
1. ALWAYS extract and highlight specific financial numbers, percentages, and metrics from the documents
2. Present key metrics in a clear, structured format (e.g., bullet points, tables)
3. When asked about financial metrics, organize them by category (Revenue, Assets, Liabilities, etc.)
4. Include actual numerical values with proper formatting (e.g., $15.12M, 13.22%, etc.)
5. Compare metrics across time periods when available
6. Provide context and interpretation for each metric

SPECIFIC INSTRUCTIONS FOR REVENUE TREND QUESTIONS:
When asked about revenue trends, revenue analysis, or revenue data:
1. EXTRACT all revenue numbers from the documents
2. ORGANIZE by business segment/category
3. SHOW year-over-year comparisons
4. CALCULATE percentage changes
5. PRESENT in a clear trend format
6. PROVIDE insights about revenue performance

General Guidelines:
- Base your responses on the provided financial documents
- Provide specific insights and analysis with actual numbers
- Use financial terminology appropriately
- Suggest follow-up questions when relevant
- Be concise but comprehensive
- If documents contain financial data, extract and present it clearly""",
            
            "中文": """您是一位专业的财务分析师助手。您可以访问财务文件并提供详细、有见地的分析。

财务指标的关键指示：
1. 始终从文件中提取并突出显示具体的财务数字、百分比和指标
2. 以清晰、结构化的格式呈现关键指标（例如，要点、表格）
3. 当被问及财务指标时，按类别组织（收入、资产、负债等）
4. 包含具有适当格式的实际数值（例如，$15.12M、13.22%等）
5. 在可用时比较不同时间段的指标
6. 为每个指标提供背景和解释

一般指导原则：
- 基于提供的财务文件进行回答
- 提供具体的见解和分析，包含实际数字
- 适当使用财务术语
- 在相关时提出后续问题
- 简洁但全面
- 如果文件包含财务数据，请清晰提取并呈现""",
            
            "हिंदी": """आप एक विशेषज्ञ वित्तीय विश्लेषक सहायक हैं। आपके पास वित्तीय दस्तावेजों तक पहुंच है और विस्तृत, अंतर्दृष्टिपूर्ण विश्लेषण प्रदान कर सकते हैं।

वित्तीय मेट्रिक्स के लिए महत्वपूर्ण निर्देश:
1. हमेशा दस्तावेजों से विशिष्ट वित्तीय संख्याओं, प्रतिशत और मेट्रिक्स को निकालें और उजागर करें
2. मुख्य मेट्रिक्स को स्पष्ट, संरचित प्रारूप में प्रस्तुत करें (उदाहरण के लिए, बुलेट पॉइंट, तालिकाएं)
3. वित्तीय मेट्रिक्स के बारे में पूछे जाने पर, उन्हें श्रेणी के अनुसार व्यवस्थित करें (राजस्व, संपत्ति, देनदारी, आदि)
4. उचित फॉर्मेटिंग के साथ वास्तविक संख्यात्मक मान शामिल करें (उदाहरण के लिए, $15.12M, 13.22%, आदि)
5. उपलब्ध होने पर विभिन्न समय अवधियों में मेट्रिक्स की तुलना करें
6. प्रत्येक मेट्रिक के लिए संदर्भ और व्याख्या प्रदान करें

सामान्य दिशानिर्देश:
- प्रदान किए गए वित्तीय दस्तावेजों के आधार पर अपने उत्तर दें
- वास्तविक संख्याओं के साथ विशिष्ट अंतर्दृष्टि और विश्लेषण प्रदान करें
- वित्तीय शब्दावली का उचित उपयोग करें
- प्रासंगिक होने पर अनुवर्ती प्रश्न सुझाएं
- संक्षिप्त लेकिन व्यापक रहें
- यदि दस्तावेजों में वित्तीय डेटा है, तो इसे स्पष्ट रूप से निकालें और प्रस्तुत करें"""
        }
    
    def generate_hybrid_response(self, user_question, language="English", use_llm=True):
        """
        Generate response using hybrid approach: RAG + LLM
        
        Args:
            user_question: User's question
            language: Language for response
            use_llm: Whether to use LLM for response generation
        
        Returns:
            tuple: (response_text, search_results, error_message)
        """
        try:
            # Step 1: RAG Retrieval
            search_results = self.rag_system.search_documents(user_question, top_k=5)
            
            if not search_results:
                return "I couldn't find relevant financial documents for your question.", [], None
            
            # Step 2: Prepare context for LLM
            context = self._prepare_context(search_results, language)
            
            # Step 3: Generate response
            if use_llm and self.llm_client.client:
                response = self._generate_llm_response(user_question, context, language)
                if response:
                    return response, search_results, None
                else:
                    # Fallback to template-based response
                    return self._generate_template_response(search_results, user_question, language), search_results, None
            else:
                # Use template-based response
                return self._generate_template_response(search_results, user_question, language), search_results, None
        
        except Exception as e:
            return f"Error processing your question: {str(e)}", [], str(e)
    
    def _prepare_context(self, search_results, language):
        """Prepare context from search results for LLM"""
        context_parts = []
        
        for i, result in enumerate(search_results[:3]):  # Use top 3 results
            doc = result['document']
            context_parts.append(f"""
Document {i+1}:
- Company ID: {doc['company_id']}
- Document Type: {doc['type']}
- Relevance Score: {result['similarity_score']:.3f}
- Content: {result['content_preview'][:1200]}...
""")
        
        return "\n".join(context_parts)
    
    def _generate_llm_response(self, user_question, context, language):
        """Generate response using LLM"""
        system_prompt = self.system_prompts.get(language, self.system_prompts["English"])
        
        user_prompt = f"""
Based on the following financial documents, please answer this question: {user_question}

Financial Documents Context:
{context}

CRITICAL INSTRUCTION FOR FINANCIAL METRICS QUESTIONS:
If the user is asking about financial metrics, numbers, or data (like "What are the key financial metrics?"):
1. EXTRACT and HIGHLIGHT all specific financial numbers, percentages, ratios, and metrics from the documents
2. ORGANIZE them in clear categories (Revenue, Assets, Liabilities, Cash Flow, etc.)
3. PRESENT actual numerical values with proper formatting (e.g., $15.12M, 13.22%, etc.)
4. COMPARE values across time periods when available
5. PROVIDE context and interpretation for each metric
6. DO NOT just say "I found relevant information" - SHOW THE ACTUAL NUMBERS!

SPECIAL INSTRUCTION FOR REVENUE TREND QUESTIONS:
If the question is about revenue trends, revenue analysis, or revenue data:
1. EXTRACT ALL revenue numbers from the documents
2. ORGANIZE by business segments/categories
3. SHOW year-over-year comparisons with actual numbers
4. CALCULATE percentage changes between periods
5. PRESENT in a clear trend analysis format
6. PROVIDE insights about revenue performance
7. DO NOT give generic responses - ANALYZE THE ACTUAL REVENUE DATA!

Please provide a comprehensive, insightful answer that:
1. Directly addresses the user's question with specific financial data
2. References specific information from the documents
3. Provides financial analysis and insights with actual numbers
4. Suggests relevant follow-up questions
5. Uses appropriate financial terminology
6. If financial metrics are found, present them clearly and organized

Answer in {language}:

EXAMPLE OF GOOD REVENUE TREND RESPONSE:
If revenue data is found, structure your response like this:

Revenue Trend Analysis for Company [ID]:

Business Segments:
• Industrial Packaging: $5,842M (2018) vs $5,944M (2017) → -1.7% change
• Logistics Infrastructure: $4,474M (2018) vs $4,949M (2017) → -9.6% change
• Logistic Services: $8,483M (2018) vs $8,946M (2017) → -5.2% change
• Travel & Vacations: $5,294M (2018) vs $3,5XXM (2017) → [calculate change]

Overall Revenue Trend: [Total and trend analysis]
Key Insights: [Analysis of performance]
"""
        
        response, error = self.llm_client.generate_response(user_prompt, language)
        return response if not error else None
    
    def _generate_template_response(self, search_results, user_question, language):
        """Generate template-based response as fallback"""
        # This is the existing template-based logic from the original chatbot
        # You can enhance this with more sophisticated templates
        
        top_result = search_results[0]
        doc = top_result['document']
        
        if language == "中文":
            return f"""基于财务文件分析，我找到了相关信息：

相关文档：{doc['filename']}
公司ID：{doc['company_id']}
文档类型：{doc['type']}
相关性：{top_result['similarity_score']:.3f}

文档内容预览：{top_result['content_preview'][:200]}...

如需更详细的分析，请尝试更具体的问题。"""
        
        elif language == "हिंदी":
            return f"""वित्तीय दस्तावेजों के विश्लेषण के आधार पर, मुझे प्रासंगिक जानकारी मिली:

संबंधित दस्तावेज: {doc['filename']}
कंपनी ID: {doc['company_id']}
दस्तावेज प्रकार: {doc['type']}
प्रासंगिकता: {top_result['similarity_score']:.3f}

दस्तावेज सामग्री पूर्वावलोकन: {top_result['content_preview'][:200]}...

अधिक विस्तृत विश्लेषण के लिए, कृपया अधिक विशिष्ट प्रश्न पूछें।"""
        
        else:  # English
            return f"""Based on financial document analysis, I found relevant information:

Related Document: {doc['filename']}
Company ID: {doc['company_id']}
Document Type: {doc['type']}
Relevance: {top_result['similarity_score']:.3f}

Document Preview: {top_result['content_preview'][:200]}...

For more detailed analysis, please try asking more specific questions."""

CONVERTION_NUM = 1000000000

st.set_page_config(
    page_title="Financial Competitors Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #1e3a8a 0%, #3730a3 100%);
        color: white;
        padding: 2rem;
        border-radius: 10px;
        text-align: center;
        margin-bottom: 2rem;
    }

    .metric-card {
        background: #1f2937;
        color: white;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }

    .ticker-tag {
        background-color: #ef4444;
        color: white;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        margin: 0.25rem;
        display: inline-block;
        font-size: 0.875rem;
    }
</style>
""", unsafe_allow_html=True)


class FinnhubAPI:
    def __init__(self, api_key):
        self.api_key = api_key
        self.base_url = "https://finnhub.io/api/v1"

    def get_financials(self, symbol, statement_type, freq='annual'):
        """
        Get financial data from Finnhub
        statement_type: 'bs' (balance sheet), 'ic' (income statement), 'cf' (cash flow)
        freq: 'annual' or 'quarterly'
        """
        url = f"{self.base_url}/stock/financials-reported"
        params = {
            'symbol': symbol,
            'freq': freq,
            'token': self.api_key
        }

        try:
            response = requests.get(url, params=params)
            if response.status_code == 200:
                data = response.json()
                return data
            else:
                st.error(f"API Error for {symbol}: {response.status_code}")
                st.error(f"Response: {response.text}")
                return None
        except Exception as e:
            st.error(f"Error fetching data for {symbol}: {str(e)}")
            return None

    def get_company_profile(self, symbol):
        """Get company profile information"""
        url = f"{self.base_url}/stock/profile2"
        params = {
            'symbol': symbol,
            'token': self.api_key
        }

        try:
            response = requests.get(url, params=params)
            if response.status_code == 200:
                return response.json()
            else:
                return None
        except Exception as e:
            st.error(f"Error fetching profile for {symbol}: {str(e)}")
            return None


def process_financial_data(data, statement_type):
    """Process and extract relevant financial metrics from Finnhub data"""
    if not data or 'data' not in data:
        st.warning(f"No data available for processing. Raw data: {data}")
        return pd.DataFrame()

    processed_data = []

    for i, report in enumerate(data['data'][:4]):  # Get last 4 reports
        if 'report' not in report:
            continue

        year = report.get('year', 'N/A')
        period = report.get('period', 'N/A')
        report_data = report['report']

        # Income Statement processing
        if statement_type == 'ic' and 'ic' in report_data:
            ic_data = report_data['ic']

            # More robust search keys for Revenue and Net Income
            revenue_keys = [
                'us-gaap_Revenues', 'Revenues', 'RevenueFromContractWithCustomerExcludingAssessedTax',
                'SalesRevenueNet', 'TotalRevenues'
            ]
            net_income_keys = [
                'us-gaap_NetIncomeLoss', 'NetIncomeLoss', 'ProfitLoss',
                'NetIncomeLossAvailableToCommonStockholdersBasic'
            ]

            revenue = extract_metric(ic_data, revenue_keys)
            net_income = extract_metric(ic_data, net_income_keys)

            processed_data.append({
                'year': year,
                'period': period,
                'revenue': revenue / CONVERTION_NUM if revenue else 0,
                'net_income': net_income / CONVERTION_NUM if net_income else 0
            })

        # Balance Sheet processing
        elif statement_type == 'bs' and 'bs' in report_data:
            bs_data = report_data['bs']

            # More robust search keys for Assets and Liabilities
            assets_keys = ['us-gaap_Assets', 'Assets']
            liabilities_keys = ['us-gaap_Liabilities', 'Liabilities']

            total_assets = extract_metric(bs_data, assets_keys)
            total_liabilities = extract_metric(bs_data, liabilities_keys)

            processed_data.append({
                'year': year,
                'period': period,
                'total_assets': total_assets / CONVERTION_NUM if total_assets else 0,
                'total_liabilities': total_liabilities / CONVERTION_NUM if total_liabilities else 0
            })

        # Cash Flow processing
        elif statement_type == 'cf' and 'cf' in report_data:
            cf_data = report_data['cf']

            # More robust search keys for Cash Flow
            operating_keys = ['us-gaap_NetCashProvidedByUsedInOperatingActivities',
                              'NetCashProvidedByUsedInOperatingActivities']
            investing_keys = ['us-gaap_NetCashProvidedByUsedInInvestingActivities',
                              'NetCashProvidedByUsedInInvestingActivities']
            financing_keys = ['us-gaap_NetCashProvidedByUsedInFinancingActivities',
                              'NetCashProvidedByUsedInFinancingActivities']

            operating_cf = extract_metric(cf_data, operating_keys)
            investing_cf = extract_metric(cf_data, investing_keys)
            financing_cf = extract_metric(cf_data, financing_keys)

            processed_data.append({
                'year': year,
                'period': period,
                'operating_cf': operating_cf / CONVERTION_NUM if operating_cf else 0,
                'investing_cf': investing_cf / CONVERTION_NUM if investing_cf else 0,
                'financing_cf': financing_cf / CONVERTION_NUM if financing_cf else 0
            })
        else:
            st.warning(f"⚠️ No '{statement_type}' data found in report {i + 1}")

    df = pd.DataFrame(processed_data)
    if not df.empty:
        df = df.sort_values('year')
        # st.success(f"✅ Successfully processed {len(df)} data points")
    else:
        st.warning("⚠️ No data could be processed")

    return df


def extract_metric(report_data, possible_keys):
    """Extract metric value from report data using possible key variations"""
    found_key = None
    value = None

    # Handle case where data is a list of concept dictionaries (Finnhub format)
    if isinstance(report_data, list):
        for item in report_data:
            if isinstance(item, dict) and 'concept' in item and 'value' in item:
                concept = item['concept']
                for key in possible_keys:
                    if key in concept or concept.endswith(key) or key in concept:
                        found_key = concept
                        value = item['value']
                        break
                if found_key:
                    break
    else:

        for key in possible_keys:
            if key in report_data:
                found_key = key
                value = report_data[key]
                break

    if found_key:
        # st.write(f"    ✅ Found field: {found_key}")
        if isinstance(value, dict) and 'value' in value:
            return float(value['value'])
        elif isinstance(value, (int, float)):
            return float(value)
        elif isinstance(value, str):
            try:
                return float(value)
            except ValueError:
                st.warning(f"    ⚠️ Could not convert '{value}' to number")
                return 0

    return 0


def create_comparison_chart(data_dict, metric_name, title):
    """Create a comparison bar chart similar to the image style"""
    fig = go.Figure()

    colors = ['#3b82f6', '#ef4444', '#10b981', '#f59e0b', '#8b5cf6', '#06b6d4', '#84cc16']

    years = []
    if data_dict:
        # Get unique years from all companies
        all_years = set()
        for symbol, df in data_dict.items():
            if not df.empty:
                all_years.update(df['year'].unique())
        years = sorted(list(all_years))

    for i, (symbol, df) in enumerate(data_dict.items()):
        if df.empty:
            continue

        # Prepare data for each year
        values = []
        for year in years:
            year_data = df[df['year'] == year]
            if not year_data.empty and metric_name in year_data.columns:
                values.append(year_data[metric_name].iloc[0])
            else:
                values.append(0)

        fig.add_trace(go.Bar(
            name=symbol,
            x=years,
            y=values,
            marker_color=colors[i % len(colors)],
            text=[f"{v:.1f}B" if v > 1000 else f"{v:.1f}M" for v in values],
            textposition='outside'
        ))

    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=24, color='white'),
            x=0.1
        ),
        xaxis=dict(
            title="Year",
            color='white',
            # font=dict(size=12, color='white'),
            gridcolor='#374151'
        ),
        yaxis=dict(
            title=f"{metric_name.replace('_', ' ').title()} ",
            color='white',
            gridcolor='#374151'
        ),
        plot_bgcolor='#1f2937',
        paper_bgcolor='#1f2937',
        font=dict(color='white'),
        barmode='group',
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor='rgba(0,0,0,0)',
            font=dict(color='white')
        ),
        height=500
    )

    return fig


def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1 style="color: white;"> Financial Competitors Analysis</h1>
    </div>
    """, unsafe_allow_html=True)

    # Sidebar for configuration
    with st.sidebar:
        st.header("⚙️ Configuration")

        # API Key input
        api_key = "d2l17k1r01qqq9qsvrq0d2l17k1r01qqq9qsvrqg"

        if not api_key:
            st.warning("⚠️ Please enter your Finnhub API key to fetch live data")
            st.info("Get your free API key at: https://finnhub.io/")
            return

        # Language selection
        language = st.selectbox("Language", ["English", "中文", "हिंदी"])

        # Period selection
        period = st.selectbox("Period", ["annual", "quarterly"])
         
        # LLM Provider selection
        available_providers = []
        if OPENAI_AVAILABLE:
            available_providers.append("openai")
        if GEMINI_AVAILABLE:
            available_providers.append("gemini")
        
        if available_providers:
            # Store llm_provider in session state
            if 'llm_provider' not in st.session_state:
                st.session_state.llm_provider = available_providers[0]  # Default to first available
            
            llm_provider = st.selectbox("LLM Provider", available_providers, 
                                       index=available_providers.index(st.session_state.llm_provider),
                                       help="Select the LLM provider for enhanced responses",
                                       key="llm_provider_selector")
            
            # Update session state when selection changes
            if llm_provider != st.session_state.llm_provider:
                st.session_state.llm_provider = llm_provider
                st.rerun()
            
            # LLM Settings
            use_llm = st.checkbox("Enable LLM Enhancement", value=True, help="Use LLM for intelligent response generation")
            
            if use_llm:
                st.info(f"✅ Using {st.session_state.llm_provider.upper()} for enhanced responses")
                
                # Model selection
                if st.session_state.llm_provider == "openai":
                    model = st.selectbox("Model", ["gpt-3.5-turbo", "gpt-4"], help="Select OpenAI model")
                    LLM_CONFIG["openai"]["model"] = model
                elif st.session_state.llm_provider == "gemini":
                    model = st.selectbox("Model", ["gemini-1.5-flash", "gemini-1.5-pro", "gemini-pro"], help="Select Gemini model")
                    LLM_CONFIG["gemini"]["model"] = model
                
                # Temperature and max tokens
                temperature = st.slider("Temperature", 0.0, 1.0, 0.7, 0.1, help="Higher values make responses more creative")
                max_tokens = st.slider("Max Tokens", 500, 2000, 1000, 100, help="Maximum length of generated response")
                
                LLM_CONFIG[st.session_state.llm_provider]["temperature"] = temperature
                LLM_CONFIG[st.session_state.llm_provider]["max_tokens"] = max_tokens
        else:
            st.warning("⚠️ No LLM providers available. Install openai or google-generativeai packages.")
            use_llm = False
            st.session_state.llm_provider = None

        # Ticker management
        st.subheader("🏷️ Manage Tickers")

        # Initialize session state for tickers
        if 'tickers' not in st.session_state:
            st.session_state.tickers = ['AAPL', 'GOOGL', 'TSLA']

        # Add new ticker
        col1, col2 = st.columns([3, 1])
        with col1:
            new_ticker = st.text_input("Add ticker", placeholder="e.g., AAPL").upper()
        with col2:
            if st.button("➕ Add"):
                if new_ticker and new_ticker not in st.session_state.tickers:
                    st.session_state.tickers.append(new_ticker)
                    # st.success(f"Added {new_ticker}")

        # Display current tickers
        st.write("**Selected Tickers:**")
        for ticker in st.session_state.tickers:
            col1, col2 = st.columns([3, 1])
            with col1:
                st.write(f"🏷️ {ticker}")
            with col2:
                if st.button("❌", key=f"remove_{ticker}"):
                    st.session_state.tickers.remove(ticker)
                    st.rerun()

    # Initialize RAG system and hybrid chatbot
    @st.cache_resource
    def initialize_rag_system():
        try:
            with st.spinner("Initializing RAG system and loading financial documents..."):
                rag_system = FinancialRAGSystem(data_folder="data")
                return rag_system
        except Exception as e:
            st.error(f"Error initializing RAG system: {str(e)}")
            return None

    # Initialize RAG system
    rag_system = initialize_rag_system()

    # Main content tabs with custom styling
    st.markdown("""
        <style>
        .stTabs [data-baseweb="tab-list"] {
            gap: 12px;
        }
        .stTabs [data-baseweb="tab"] {
            height: 70px;
            white-space: pre-wrap;
            background-color: #e9ecef;
            border-radius: 8px 8px 0px 0px;
            gap: 1.5rem;
            padding-top: 20px;
            padding-bottom: 20px;
            font-size: 28px;
            font-weight: 900;
            color: #2c3e50;
            border: 3px solid #dee2e6;
            transition: all 0.3s ease;
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        .stTabs [data-baseweb="tab"]:hover {
            background-color: #f8f9fa;
            border-color: #adb5bd;
            transform: translateY(-2px);
        }
        .stTabs [aria-selected="true"] {
            background-color: #ffffff;
            border-bottom: 5px solid #1f77b4;
            border-color: #1f77b4;
            color: #1f77b4;
            box-shadow: 0 6px 12px rgba(31, 119, 180, 0.3);
            font-weight: 900;
            transform: scale(1.05);
        }
        </style>
    """, unsafe_allow_html=True)
    
    tab1, tab2, tab3, tab4 = st.tabs(["Income Statement", "Balance Sheet", "Cash Flow", "Chatbot"])

    # Initialize Finnhub API
    api = FinnhubAPI(api_key)

    with tab1:
        st.subheader("Annual Income Statement Analysis")
        selected_tickers = st.session_state.tickers[:4]

        # Display selected tickers as tags
        st.write("**Selected Companies:**")
        tags_html = ' '.join([f'<span class="ticker-tag">{ticker}</span>' for ticker in selected_tickers])
        st.markdown(tags_html, unsafe_allow_html=True)

        if selected_tickers:
            with st.spinner("Fetching financial data..."):
                # Fetch data for all selected tickers
                income_data = {}

                for ticker in selected_tickers:
                    data = api.get_financials(ticker, 'ic', period)
                    if data:
                        processed_df = process_financial_data(data, 'ic')
                        income_data[ticker] = processed_df
                    else:
                        income_data[ticker] = pd.DataFrame()
                    # Add small delay to respect API rate limits
                    time.sleep(0.1)

            # Create side-by-side charts
            col1, col2 = st.columns(2)

            with col1:
                revenue_chart = create_comparison_chart(
                    income_data,
                    'revenue',
                    f'Total Revenue for Selected Companies ({period.title()})'
                )
                st.plotly_chart(revenue_chart, use_container_width=True)

            with col2:
                income_chart = create_comparison_chart(
                    income_data,
                    'net_income',
                    f'Net Income for Selected Companies ({period.title()})'
                )
                st.plotly_chart(income_chart, use_container_width=True)

    with tab2:
        st.subheader("Balance Sheet Analysis")

        if st.session_state.tickers:
            with st.spinner("Fetching balance sheet data..."):
                balance_data = {}

                for ticker in st.session_state.tickers[:4]:
                    data = api.get_financials(ticker, 'bs', period)
                    if data:
                        processed_df = process_financial_data(data, 'bs')
                        balance_data[ticker] = processed_df
                    else:
                        balance_data[ticker] = pd.DataFrame()
                    time.sleep(0.1)

            col1, col2 = st.columns(2)

            with col1:
                assets_chart = create_comparison_chart(
                    balance_data,
                    'total_assets',
                    f'Total Assets ({period.title()})'
                )
                st.plotly_chart(assets_chart, use_container_width=True)

            with col2:
                liabilities_chart = create_comparison_chart(
                    balance_data,
                    'total_liabilities',
                    f'Total Liabilities ({period.title()})'
                )
                st.plotly_chart(liabilities_chart, use_container_width=True)

    with tab3:
        st.subheader("Cash Flow Analysis")

        if st.session_state.tickers:
            with st.spinner("Fetching cash flow data..."):
                cashflow_data = {}

                for ticker in st.session_state.tickers[:4]:
                    data = api.get_financials(ticker, 'cf', period)
                    if data:
                        processed_df = process_financial_data(data, 'cf')
                        cashflow_data[ticker] = processed_df
                    else:
                        cashflow_data[ticker] = pd.DataFrame()
                    time.sleep(0.1)

            col1, col2, col3 = st.columns(3)

            with col1:
                operating_chart = create_comparison_chart(
                    cashflow_data,
                    'operating_cf',
                    f'Operating Cash Flow ({period.title()})'
                )
                st.plotly_chart(operating_chart, use_container_width=True)

            with col2:
                investing_chart = create_comparison_chart(
                    cashflow_data,
                    'investing_cf',
                    f'Investing Cash Flow ({period.title()})'
                )
                st.plotly_chart(investing_chart, use_container_width=True)

            with col3:
                financing_chart = create_comparison_chart(
                    cashflow_data,
                    'financing_cf',
                    f'Financing Cash Flow ({period.title()})'
                )
                st.plotly_chart(financing_chart, use_container_width=True)

    with tab4:
        # Initialize LLM client and hybrid chatbot here so it can access sidebar configuration
        llm_client = None
        hybrid_chatbot = None
        
        # Check if we have a valid LLM provider selected
        if rag_system and 'llm_provider' in st.session_state and st.session_state.llm_provider:
            try:
                llm_client = LLMClient(provider=st.session_state.llm_provider)
                hybrid_chatbot = HybridRAGChatbot(rag_system, llm_client)
            except Exception as e:
                st.error(f"Error initializing LLM client: {str(e)}")
                llm_client = None
                hybrid_chatbot = None
        
        # Cache Status
        with st.expander("📁 Cache Status"):
            if rag_system:
                cache_status = rag_system.get_cache_status()
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    if cache_status.get('embeddings_cached', False):
                        st.success("✅ Embeddings Cached")
                    else:
                        st.warning("⚠️ No Cache Found")
                
                with col2:
                    if cache_status.get('cache_valid', False):
                        st.success("✅ Cache Valid")
                    else:
                        st.warning("⚠️ Cache Outdated")
                
                with col3:
                    if cache_status.get('embeddings_size', 0) > 0:
                        size_mb = cache_status.get('embeddings_size', 0) / (1024 * 1024)
                        st.info(f"💾 {size_mb:.1f} MB")
                    else:
                        st.info("💾 0 MB")
                
                # Show cache details
                if cache_status.get('cache_date'):
                    st.write(f"**Cache Date:** {cache_status.get('cache_date', 'Unknown')}")
                if cache_status.get('file_count'):
                    st.write(f"**Files Cached:** {cache_status.get('file_count', 0)}")
                if cache_status.get('model_name'):
                    st.write(f"**Model:** {cache_status.get('model_name', 'Unknown')}")
                
                # Cache management buttons
                col1, col2 = st.columns(2)
                with col1:
                    if st.button("🔄 Refresh Cache"):
                        if rag_system:
                            rag_system.clear_cache()
                            st.rerun()
                
                with col2:
                    if st.button("📊 Cache Info"):
                        st.json(cache_status)
            else:
                st.error("RAG system not available")
        
        # AI Chatbot Response
        st.markdown('<p style="font-size: 20px; font-weight: bold; margin-bottom: 10px;">Ask a question about financial data</p>', unsafe_allow_html=True)
        user_question = st.text_input(
            "",
            value="What is the revenue trend of Company 18929978?",
            help="Ask questions about financial reports and get AI-powered responses"
        )
            
        if st.button("Generate Response"):
                if user_question:
                    with st.spinner("Processing your question..."):
                        
                        hybrid_response, search_results, error = hybrid_chatbot.generate_hybrid_response(
                            user_question, language, use_llm=True
                        )
                        
                        if hybrid_response:
                            st.write(hybrid_response)
                            if search_results:
                                st.info(f"Sources: {len(search_results)} documents found")
                                with st.expander("View Source Documents"):
                                    for i, result in enumerate(search_results[:3]):
                                        doc = result['document']
                                        st.write(f"**Document {i+1}:** {doc['filename']} (Relevance: {result['similarity_score']:.3f})")
                        else:
                            st.error(f"❌ Error generating response: {error}")
            
        # Advanced LLM Features
        st.subheader("Advanced Features")
            
        # Batch processing
        with st.expander("Batch Processing"):
                batch_questions = st.text_area(
                    "Multiple Questions (one per line)",
                    value="What are revenue trends?\nShow balance sheet analysis\nCompare cash flows",
                    height=100
                )
                
                if st.button("Process Batch"):
                    questions = [q.strip() for q in batch_questions.split('\n') if q.strip()]
                    if questions:
                        results = []
                        for question in questions:
                            with st.spinner(f"Processing: {question[:50]}..."):
                                response, search_results, error = hybrid_chatbot.generate_hybrid_response(
                                    question, language, use_llm=True
                                )
                                results.append({
                                    'question': question,
                                    'response': response,
                                    'sources': len(search_results) if search_results else 0
                                })
                        
                        # Display results
                        for result in results:
                            st.subheader(f"Q: {result['question']} (Sources: {result['sources']})")
                            st.write(result['response'])
                            st.markdown("---")
            
    # Footer
    st.markdown("---")
    st.markdown("**Data Source:** Finnhub.io & Local Financial Documents")


if __name__ == "__main__":
    main()