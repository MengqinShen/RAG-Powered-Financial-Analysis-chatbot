import os
import re
import json
from typing import List, Dict, Any
from pathlib import Path
import pandas as pd
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import pickle
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FinancialRAGSystem:
    def __init__(self, data_folder: str = "data", model_name: str = "all-MiniLM-L6-v2"):
        self.data_folder = Path(data_folder)
        self.model_name = model_name
        self.embedding_model = None
        self.documents = []
        self.embeddings = None
        self.document_metadata = []
        
        # Language mappings for multilingual support
        self.language_mappings = {
            "English": {
                "income_statement": "Income Statement",
                "balance_sheet": "Balance Sheet", 
                "cash_flow": "Cash Flow",
                "notes": "Notes",
                "others": "Others"
            },
            "中文": {
                "income_statement": "利润表",
                "balance_sheet": "资产负债表",
                "cash_flow": "现金流量表", 
                "notes": "附注",
                "others": "其他"
            },
            "हिंदी": {
                "income_statement": "आय विवरण",
                "balance_sheet": "बैलेंस शीट",
                "cash_flow": "नकदी प्रवाह",
                "notes": "टिप्पणियां",
                "others": "अन्य"
            }
        }
        
        # Initialize the system
        self._initialize_system()
    
    def _initialize_system(self):
        """Initialize the embedding model and load documents"""
        try:
            logger.info("Loading sentence transformer model...")
            self.embedding_model = SentenceTransformer(self.model_name)
            logger.info("Model loaded successfully")
            
            # Try to load existing embeddings first
            embeddings_file = "financial_embeddings.pkl"
            cache_file = "financial_cache_info.json"
            
            if os.path.exists(embeddings_file) and os.path.exists(cache_file):
                try:
                    # Check if cache is still valid
                    if self._is_cache_valid(embeddings_file, cache_file):
                        logger.info("Found valid cached embeddings, loading...")
                        self.load_embeddings(embeddings_file)
                        logger.info("Embeddings loaded successfully from cache")
                        return
                    else:
                        logger.info("Cache is outdated, regenerating embeddings...")
                except Exception as e:
                    logger.warning(f"Could not load existing embeddings: {str(e)}")
            
            # Load and process documents
            self._load_documents()
            
            # Generate embeddings
            self._generate_embeddings()
            
            # Save embeddings and cache info
            self.save_embeddings(embeddings_file)
            self._save_cache_info(cache_file)
            logger.info("Embeddings generated and cached successfully")
            
        except Exception as e:
            logger.error(f"Error initializing system: {str(e)}")
            raise
    
    def _load_documents(self):
        """Load and process all HTML documents from the data folder"""
        logger.info("Loading documents from data folder...")
        
        # Define document types and their folders
        doc_types = {
            "income_statement": "Income Statement",
            "balance_sheet": "Balance Sheets", 
            "cash_flow": "Cash Flow",
            "notes": "Notes",
            "others": "Others"
        }
        
        for doc_type, folder_name in doc_types.items():
            folder_path = self.data_folder / folder_name
            if folder_path.exists():
                logger.info(f"Processing {folder_name} documents...")
                self._process_folder(folder_path, doc_type)
        
        logger.info(f"Total documents loaded: {len(self.documents)}")
    
    def _process_folder(self, folder_path: Path, doc_type: str):
        """Process all HTML files in a folder"""
        html_files = list(folder_path.glob("*.html"))
        
        for html_file in html_files:
            try:
                # Extract company ID and table number from filename
                filename = html_file.stem
                company_id, table_num = self._extract_file_info(filename)
                
                # Parse HTML content
                with open(html_file, 'r', encoding='utf-8') as f:
                    html_content = f.read()
                
                # Extract text content
                text_content = self._extract_text_from_html(html_content)
                
                # Create document entry
                document = {
                    'id': f"{doc_type}_{company_id}_{table_num}",
                    'content': text_content,
                    'type': doc_type,
                    'company_id': company_id,
                    'table_num': table_num,
                    'filename': filename,
                    'file_path': str(html_file),
                    'metadata': {
                        'doc_type': doc_type,
                        'company_id': company_id,
                        'table_num': table_num,
                        'filename': filename
                    }
                }
                
                self.documents.append(document)
                self.document_metadata.append(document['metadata'])
                
            except Exception as e:
                logger.warning(f"Error processing {html_file}: {str(e)}")
                continue
    
    def _extract_file_info(self, filename: str) -> tuple:
        """Extract company ID and table number from filename"""
        # Pattern: company_id_table_num
        parts = filename.split('_')
        if len(parts) >= 2:
            company_id = parts[0]
            table_num = parts[1] if len(parts) > 1 else "1"
            return company_id, table_num
        return filename, "1"
    
    def _extract_text_from_html(self, html_content: str) -> str:
        """Extract clean text content from HTML"""
        try:
            soup = BeautifulSoup(html_content, 'html.parser')
            
            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()
            
            # Extract text
            text = soup.get_text()
            
            # Clean up text
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = ' '.join(chunk for chunk in chunks if chunk)
            
            return text
            
        except Exception as e:
            logger.warning(f"Error parsing HTML: {str(e)}")
            return html_content
    
    def _generate_embeddings(self):
        """Generate embeddings for all documents"""
        if not self.documents:
            logger.warning("No documents to embed")
            return
        
        logger.info("Generating embeddings...")
        
        # Extract text content for embedding
        texts = [doc['content'] for doc in self.documents]
        
        # Generate embeddings
        self.embeddings = self.embedding_model.encode(texts, show_progress_bar=True)
        
        logger.info("Embeddings generated successfully")
    
    def search_documents(self, query: str, top_k: int = 5, doc_type: str = None) -> List[Dict]:

        if self.embeddings is None or len(self.embeddings) == 0 or len(self.documents) == 0:
            logger.warning("No documents or embeddings available")
            return []
        
        # Generate query embedding
        query_embedding = self.embedding_model.encode([query])
        
        # Calculate similarities
        similarities = cosine_similarity(query_embedding, self.embeddings)[0]
        
        # Create results with scores
        results = []
        for i, similarity in enumerate(similarities):
            doc = self.documents[i]
            
            # Apply document type filter if specified
            if doc_type and doc['type'] != doc_type:
                continue
            
            results.append({
                'document': doc,
                'similarity_score': similarity,
                'content_preview': doc['content'][:200] + "..." if len(doc['content']) > 200 else doc['content']
            })
        
        # Sort by similarity score and return top_k
        results.sort(key=lambda x: x['similarity_score'], reverse=True)
        return results[:top_k]
    
    def get_financial_summary(self, company_id: str = None, doc_type: str = None) -> Dict:

        filtered_docs = []
        
        for doc in self.documents:
            if company_id and doc['company_id'] != company_id:
                continue
            if doc_type and doc['type'] != doc_type:
                continue
            filtered_docs.append(doc)
        
        summary = {
            'total_documents': len(filtered_docs),
            'document_types': {},
            'companies': {},
            'recent_documents': []
        }
        
        for doc in filtered_docs:
            # Count by document type
            doc_type = doc['type']
            summary['document_types'][doc_type] = summary['document_types'].get(doc_type, 0) + 1
            
            # Count by company
            company = doc['company_id']
            summary['companies'][company] = summary['companies'].get(company, 0) + 1
        
        # Get recent documents (last 10)
        summary['recent_documents'] = filtered_docs[-10:] if filtered_docs else []
        
        return summary
    
    def get_available_companies(self) -> List[str]:
        """Get list of available company IDs"""
        return list(set(doc['company_id'] for doc in self.documents))
    
    def get_available_document_types(self) -> List[str]:
        """Get list of available document types"""
        return list(set(doc['type'] for doc in self.documents))
    
    def save_embeddings(self, filepath: str):
        """Save embeddings to file for faster loading"""
        try:
            with open(filepath, 'wb') as f:
                pickle.dump({
                    'embeddings': self.embeddings,
                    'documents': self.documents,
                    'metadata': self.document_metadata
                }, f)
            logger.info(f"Embeddings saved to {filepath}")
        except Exception as e:
            logger.error(f"Error saving embeddings: {str(e)}")
    
    def load_embeddings(self, filepath: str):
        """Load embeddings from file"""
        try:
            with open(filepath, 'rb') as f:
                data = pickle.load(f)
                self.embeddings = data['embeddings']
                self.documents = data['documents']
                self.document_metadata = data['metadata']
            logger.info(f"Embeddings loaded from {filepath}")
        except Exception as e:
            logger.error(f"Error loading embeddings: {str(e)}")
    
    def get_language_specific_text(self, text: str, language: str) -> str:
        """Get language-specific text based on user's language preference"""
        if language not in self.language_mappings:
            return text
        
        # For now, return the original text
        # In a full implementation, you could have translations
        return text
    
    def _is_cache_valid(self, embeddings_file: str, cache_file: str) -> bool:
        """Check if the cached embeddings are still valid"""
        try:
            # Load cache info
            with open(cache_file, 'r') as f:
                cache_info = json.load(f)
            
            # Check if embeddings file exists and is not empty
            if not os.path.exists(embeddings_file) or os.path.getsize(embeddings_file) == 0:
                return False
            
            # Check if data folder has changed since last cache
            data_folder = Path(self.data_folder)
            if not data_folder.exists():
                return False
            
            # Get current file count and modification times
            current_file_count = 0
            current_mod_times = []
            
            for folder_name in ["Income Statement", "Balance Sheets", "Cash Flow", "Notes", "Others"]:
                folder_path = data_folder / folder_name
                if folder_path.exists():
                    for file_path in folder_path.glob("*.html"):
                        current_file_count += 1
                        current_mod_times.append(os.path.getmtime(file_path))
            
            # Compare with cached info
            if (cache_info.get('file_count', 0) != current_file_count or
                cache_info.get('last_modified', 0) != max(current_mod_times) if current_mod_times else 0):
                return False
            
            return True
            
        except Exception as e:
            logger.warning(f"Error checking cache validity: {str(e)}")
            return False
    
    def _save_cache_info(self, cache_file: str):
        """Save cache information for validation"""
        try:
            data_folder = Path(self.data_folder)
            cache_info = {
                'file_count': 0,
                'last_modified': 0,
                'cache_date': datetime.now().isoformat(),
                'model_name': self.model_name
            }
            
            # Count files and get latest modification time
            for folder_name in ["Income Statement", "Balance Sheets", "Cash Flow", "Notes", "Others"]:
                folder_path = data_folder / folder_name
                if folder_path.exists():
                    for file_path in folder_path.glob("*.html"):
                        cache_info['file_count'] += 1
                        mod_time = os.path.getmtime(file_path)
                        if mod_time > cache_info['last_modified']:
                            cache_info['last_modified'] = mod_time
            
            # Save cache info
            with open(cache_file, 'w') as f:
                json.dump(cache_info, f, indent=2)
            
            logger.info(f"Cache info saved to {cache_file}")
            
        except Exception as e:
            logger.error(f"Error saving cache info: {str(e)}")
    
    def clear_cache(self):
        """Clear all cached embeddings and cache info"""
        try:
            cache_files = ["financial_embeddings.pkl", "financial_cache_info.json"]
            for file in cache_files:
                if os.path.exists(file):
                    os.remove(file)
                    logger.info(f"Removed cache file: {file}")
            logger.info("Cache cleared successfully")
        except Exception as e:
            logger.error(f"Error clearing cache: {str(e)}")
    
    def get_cache_status(self) -> Dict:
        """Get information about the current cache status"""
        try:
            embeddings_file = "financial_embeddings.pkl"
            cache_file = "financial_cache_info.json"
            
            status = {
                'embeddings_cached': os.path.exists(embeddings_file),
                'cache_info_exists': os.path.exists(cache_file),
                'embeddings_size': os.path.getsize(embeddings_file) if os.path.exists(embeddings_file) else 0,
                'cache_valid': False
            }
            
            if status['embeddings_cached'] and status['cache_info_exists']:
                status['cache_valid'] = self._is_cache_valid(embeddings_file, cache_file)
                
                # Load cache info for more details
                try:
                    with open(cache_file, 'r') as f:
                        cache_info = json.load(f)
                    status['cache_date'] = cache_info.get('cache_date', 'Unknown')
                    status['file_count'] = cache_info.get('file_count', 0)
                    status['model_name'] = cache_info.get('model_name', 'Unknown')
                except:
                    pass
            
            return status
            
        except Exception as e:
            logger.error(f"Error getting cache status: {str(e)}")
            return {'error': str(e)} 