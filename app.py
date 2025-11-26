#http://localhost:8501

from src import PDFRetrievalSystem, Config

import warnings
warnings.filterwarnings('ignore', message='.*ScriptRunContext.*')

import streamlit as st
import os
import shutil
from pathlib import Path
import logging

# Import the core system
from src import PDFRetrievalSystem, Config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="PDF Embedding Search",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .big-font {
        font-size:20px !important;
        font-weight: bold;
    }
    .result-box {
        padding: 20px;
        border-radius: 10px;
        background-color: #f0f2f6;
        margin: 10px 0;
    }
    </style>
    """, unsafe_allow_html=True)


# ============================================================================
# Session State Initialization
# ============================================================================

@st.cache_resource
def initialize_system():
    """Initialize the system once and cache it"""
    system = PDFRetrievalSystem()
    try:
        system.load_all_pdfs()
        logger.info("Loaded existing PDFs on startup")
    except Exception as e:
        logger.warning(f"No existing PDFs to load: {e}")
    return system


# Initialize system
if 'system' not in st.session_state:
    st.session_state.system = initialize_system()


# ============================================================================
# Sidebar
# ============================================================================

with st.sidebar:
    st.title("📚 PDF Search System")
    st.markdown("---")
    
    # System stats
    st.subheader("📊 System Statistics")
    try:
        indexed_pdfs = st.session_state.system.storage.get_all_pdfs()
        total_pages = sum(
            len(st.session_state.system.retrieval.pdf_metadata.get(pdf, []))
            for pdf in indexed_pdfs
        )
        
        col1, col2 = st.columns(2)
        col1.metric("PDFs", len(indexed_pdfs))
        col2.metric("Pages", total_pages)
        
        if indexed_pdfs:
            st.markdown("**Indexed Documents:**")
            for pdf in indexed_pdfs:
                st.text(f"• {pdf}")
    except Exception as e:
        st.error(f"Error loading stats: {e}")
    
    st.markdown("---")
    
    # Model info
    st.subheader("🤖 Model Info")
    st.text(f"Model: {st.session_state.system.config.model_name}")
    
    st.markdown("---")
    
    # Clear data button
    if st.button("🗑️ Clear All Data", type="secondary"):
        try:
            for dir_path in [st.session_state.system.config.embeddings_dir, 
                           st.session_state.system.config.metadata_dir]:
                if dir_path.exists():
                    shutil.rmtree(dir_path)
                    dir_path.mkdir(parents=True)
            
            st.session_state.system.retrieval.pdf_embeddings.clear()
            st.session_state.system.retrieval.pdf_metadata.clear()
            st.success("✅ All data cleared!")
            st.rerun()
        except Exception as e:
            st.error(f"❌ Error: {e}")


# ============================================================================
# Main Content
# ============================================================================

st.title("📚 PDF Embedding-Based Retrieval System")
st.markdown("Upload PDFs and search through them using semantic similarity")

# Create tabs
tab1, tab2 = st.tabs(["📤 Upload PDFs", "🔍 Search"])

# ============================================================================
# Tab 1: Upload PDFs
# ============================================================================

with tab1:
    st.header("Upload and Process PDFs")
    st.markdown("Upload one or more PDF files to add them to the search index.")
    
    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=['pdf'],
        accept_multiple_files=True,
        help="Select one or more PDF files to process"
    )
    
    if uploaded_files:
        st.info(f"📄 {len(uploaded_files)} file(s) selected")
        
        if st.button("🚀 Process PDFs", type="primary"):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            results = []
            for i, uploaded_file in enumerate(uploaded_files):
                try:
                    status_text.text(f"Processing {uploaded_file.name}...")
                    
                    # Save uploaded file
                    file_path = st.session_state.system.config.pdfs_dir / uploaded_file.name
                    with open(file_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    # Process the PDF
                    st.session_state.system.process_pdf(str(file_path))
                    results.append(f"✅ {uploaded_file.name}")
                    
                except Exception as e:
                    results.append(f"❌ {uploaded_file.name}: {str(e)}")
                    logger.error(f"Error processing {uploaded_file.name}: {e}")
                
                # Update progress
                progress_bar.progress((i + 1) / len(uploaded_files))
            
            status_text.empty()
            progress_bar.empty()
            
            # Show results
            st.success("Processing complete!")
            for result in results:
                if "✅" in result:
                    st.success(result)
                else:
                    st.error(result)
            
            # Reload page to update stats
            st.rerun()
    
    # Instructions
    with st.expander("ℹ️ Instructions"):
        st.markdown("""
        1. Click **Browse files** to select PDFs
        2. Select one or more PDF files
        3. Click **Process PDFs** to add them to the index
        4. Wait for processing to complete
        5. Go to the **Search** tab to query your documents
        """)


# ============================================================================
# Tab 2: Search
# ============================================================================

with tab2:
    st.header("Search Indexed PDFs")
    st.markdown("Enter a query to find the most relevant pages across all indexed documents.")
    
    # Search input
    col1, col2 = st.columns([3, 1])
    
    with col1:
        search_query = st.text_input(
            "Search Query",
            placeholder="e.g., machine learning algorithms, climate change impacts...",
            help="Enter your search query in natural language"
        )
    
    with col2:
        top_k = st.slider(
            "Results",
            min_value=1,
            max_value=20,
            value=5,
            help="Number of results to return"
        )
    
    # Search button
    if st.button("🔍 Search", type="primary"):
        if not search_query.strip():
            st.warning("⚠️ Please enter a search query")
        else:
            try:
                with st.spinner("Searching..."):
                    results = st.session_state.system.search(search_query, top_k=top_k)
                
                if not results:
                    st.warning("No results found. Try uploading PDFs first or using a different query.")
                else:
                    st.success(f"Found {len(results)} relevant pages")
                    
                    # Display results
                    for i, result in enumerate(results, 1):
                        with st.container():
                            st.markdown(f"### Result {i}")
                            
                            col1, col2, col3 = st.columns([2, 1, 1])
                            col1.markdown(f"**PDF:** {result['pdf_name']}")
                            col2.markdown(f"**Page:** {result['page_num']}")
                            col3.markdown(f"**Score:** {result['score']:.4f}")
                            
                            # Show content in expander
                            with st.expander("📄 View Content", expanded=(i <= 2)):
                                st.markdown(result['text'])
                            
                            st.markdown("---")
            
            except Exception as e:
                st.error(f"❌ Error during search: {str(e)}")
                logger.error(f"Search error: {e}")
    
    
    # Tips
    with st.expander("📝 Search Tips"):
        st.markdown("""
        - Use natural language queries
        - Be specific about what you're looking for
        - Higher similarity scores indicate better matches (closer to 1.0)
        - Try different phrasings if you don't get good results
        - The system uses semantic search, so it understands meaning, not just keywords
        """)


# ============================================================================
# Footer
# ============================================================================

st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p>Built with Streamlit | Powered by Sentence Transformers</p>
</div>
""", unsafe_allow_html=True)