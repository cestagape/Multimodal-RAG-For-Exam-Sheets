#http://localhost:8501

from src import PDFRetrievalSystem
from src.evaluator import Evaluator
from src.model_registry import ModelRegistry
from src.config import Config

import warnings
warnings.filterwarnings('ignore', message='.*ScriptRunContext.*')

import streamlit as st
import shutil
import logging
import json
import pandas as pd
import altair as alt
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="PDF Embedding Search",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS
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


def initialize_system(model_name=None, extraction_method=None):
    """Initialize the system"""
    config = Config(model_name=model_name, text_extraction_method=extraction_method) if model_name else Config()
    system = PDFRetrievalSystem(config)
    try:
        system.load_all_pdfs()
        logger.info(f"Loaded existing PDFs for {config.model_name}")
    except Exception as e:
        logger.warning(f"No existing PDFs to load: {e}")
    return system


# Initialize system defaut
if 'system' not in st.session_state:
    st.session_state.system = initialize_system()


# ============================================================================
# Sidebar
# ============================================================================

with st.sidebar:
    st.title("PDF Search System")
    st.markdown("---")
    
    # System stats
    st.subheader("System Statistics")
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
    
    # Available models info
    st.subheader("Available Models")
    for model_name in ModelRegistry.list_models():
        spec = ModelRegistry.get_model_spec(model_name)
        active_marker = "✅ " if model_name == st.session_state.system.config.model_name else ""
        with st.expander(f"{active_marker}{model_name}"):
            st.markdown(f"**Type:** { 'Multimodal' if spec.is_multimodal else 'Text-based' }")
            st.caption(spec.description)
            
    st.markdown("---")
    
    # Delete button
    if st.button("🗑️ Clear All Data", type="secondary"):
        try:
            for dir_path in [st.session_state.system.config.embeddings_dir, 
                           st.session_state.system.config.metadata_dir]:
                if dir_path.exists():
                    shutil.rmtree(dir_path)
                    dir_path.mkdir(parents=True)
            
            st.session_state.system.retrieval.pdf_embeddings.clear()
            st.session_state.system.retrieval.pdf_metadata.clear()
            st.success("All data cleared!")
            st.rerun()
        except Exception as e:
            st.error(f"Error: {e}")


# ============================================================================
# Main Content
# ============================================================================

st.title("📚 PDF Embedding-Based Retrieval System")
st.markdown("Upload PDFs and search through them using semantic similarity")

# Create tabs
tab1, tab2, tab3 = st.tabs(["📤 Upload PDFs", "🔍 Search", "📊 Evaluation"])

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
        
        if st.button("Process PDFs", type="primary"):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            results = []
            for i, uploaded_file in enumerate(uploaded_files):
                try:
                    status_text.text(f"Processing {uploaded_file.name}...")
                    
                    file_path = st.session_state.system.config.pdfs_dir / uploaded_file.name
                    with open(file_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    st.session_state.system.process_pdf(str(file_path))
                    results.append(f"Uploaded: {uploaded_file.name}")
                    
                except Exception as e:
                    results.append(f"{uploaded_file.name}: {str(e)}")
                    logger.error(f"Error processing {uploaded_file.name}: {e}")
                
                progress_bar.progress((i + 1) / len(uploaded_files))
            
            status_text.empty()
            progress_bar.empty()
            
            st.success("Processing complete!")
            for result in results:
                if "uploaded" in result:
                    st.success(result)
                else:
                    st.error(result)
            
            st.rerun()
    
    # Instructions
    with st.expander("Instructions"):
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
    
    # --- Configuration Section ---
    col_cfg1, col_cfg2 = st.columns(2)
        
    with col_cfg1:
        # Model Selection
        available_models = ModelRegistry.list_models()
        # Ensure current model is valid
        current_model = st.session_state.system.config.model_name
        if current_model not in available_models:
             current_model = available_models[0]
        
        selected_model = st.selectbox(
            "Select Model", 
            available_models,
            index=available_models.index(current_model),
            help="Choose the embedding model to use"
        )

    # Determine if selected model is multimodal
    try:
        is_multimodal = ModelRegistry.get_model_spec(selected_model).is_multimodal
    except:
        is_multimodal = False

    with col_cfg2:
        # Text Extraction Selection (Only for text models)
        extraction_options = ["pymupdf", "tesseract", "rapidocr", "docling"]
        extraction_labels = {
            "pymupdf": "Direct Text (Fast)",
            "tesseract": "Tesseract OCR",
            "rapidocr": "RapidOCR",
            "docling":  "Docling"
        }
        
        current_extract = st.session_state.system.config.text_extraction_method
        if current_extract not in extraction_options:
            current_extract = extraction_options[0]
            
        selected_extraction = st.selectbox(
            "Text Extraction Method",
            extraction_options,
            index=extraction_options.index(current_extract),
            format_func=lambda x: extraction_labels.get(x, x),
            disabled=is_multimodal,
            help="Method to extract text from PDFs (OCR or Direct)"
        )

    # Automatic System Reload Logic
    # Check if configuration changed
    config_changed = (
        selected_model != st.session_state.system.config.model_name or 
        (not is_multimodal and selected_extraction != st.session_state.system.config.text_extraction_method)
    )
    
    if config_changed:
        with st.spinner(f"Switching to {selected_model}..."):
             # For multimodal, extraction method doesn't matter, but passing it is fine
             st.session_state.system = initialize_system(
                model_name=selected_model,
                extraction_method=selected_extraction
             )
             st.rerun()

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
            st.warning("Please enter a search query")
        else:
            try:
                with st.spinner("Searching..."):
                    results = st.session_state.system.search(search_query, top_k=top_k)
                
                if not results:
                    st.warning("No results found. Try uploading PDFs first or using a different query.")
                else:
                    st.success(f"Found {len(results)} relevant pages")
                    
                    for i, result in enumerate(results, 1):
                        with st.container():
                            st.markdown(f"### Result {i}")
                            
                            col1, col2, col3 = st.columns([2, 1, 1])
                            col1.markdown(f"**PDF:** {result['pdf_name']}")
                            col2.markdown(f"**Page:** {result['page_num']}")
                            col3.markdown(f"**Score:** {result['score']:.4f}")
                            
                            with st.expander("View Content", expanded=(i <= 2)):
                                st.markdown(result['text'])
                            
                            st.markdown("---")
            
            except Exception as e:
                st.error(f"Error during search: {str(e)}")
                logger.error(f"Search error: {e}")
    
    
    # Tips
    with st.expander("Search Tips"):
        st.markdown("""
        - Use natural language queries
        - Be specific about what you're looking for
        - Higher similarity scores indicate better matches (closer to 1.0)
        - Try different phrasings if you don't get good results
        - The system uses semantic search, so it understands meaning, not just keywords
        """)

# ============================================================================
# Tab 3: Evaluation
# ============================================================================

with tab3:
    st.header("📊 System Evaluation")
    st.markdown("Compare different models against a ground truth dataset.")
    
    # 1. Test Data Selection
    st.subheader("1. Test Data")
    data_source = st.radio("Data Source", ["Select from repository", "Upload JSON"], horizontal=True)
    
    test_data = None
    dataset_name = None
    
    if data_source == "Upload JSON":
        uploaded_file = st.file_uploader("Upload Ground Truth JSON", type=['json'], help="Upload a JSON file with queries and relevant pages")
        if uploaded_file:
            test_data = json.load(uploaded_file)
            dataset_name = uploaded_file.name
    else:
        test_data_dir = Path("data/test_data")
        if test_data_dir.exists():
            files = sorted([f.name for f in test_data_dir.glob("*.json")])
            if files:
                selected_file = st.selectbox("Select Test Dataset", files)
                if selected_file:
                    try:
                        with open(test_data_dir / selected_file, "r", encoding="utf-8") as f:
                            test_data = json.load(f)
                        dataset_name = selected_file
                    except Exception as e:
                        st.error(f"Error loading file: {e}")
            else:
                st.warning("No JSON files found in data/test_data")
        else:
            st.error("data/test_data directory not found")
            
    if test_data:
        st.info(f"Loaded dataset: {dataset_name} ({len(test_data)} cases)")
    
    # 2. Select Models
    st.subheader("2. Configuration")
    
    col_eval_conf1, col_eval_conf2 = st.columns(2)
    
    with col_eval_conf1:
        available_models = ModelRegistry.list_models()
        
        selected_models = st.multiselect(
            "Select Models to Evaluate",
            options=available_models,
            default=[available_models[0]] if available_models else []
        )
        
    with col_eval_conf2:
        # Extraction Method for evaluation
        eval_extraction_method = st.selectbox(
            "Text Extraction Method (for text models)",
            options=["pymupdf", "tesseract", "rapidocr", "docling"],
            index=0,
            help="This method will be used for all text-based models in the evaluation."
        )
    
    ingest_data = st.checkbox(
        "Re-ingest Documents", 
        value=False,
        help="If checked, the system will re-process all PDFs in the data/pdfs folder for each model. This is slow but ensures the index is fresh."
    )
    
    # 3. Run Evaluation
    if st.button("🚀 Run Evaluation", type="primary"):
        if not test_data:
            st.error("Please select or upload a test dataset.")
        elif not selected_models:
            st.error("Please select at least one model.")
        else:
            try:
                # Initialize Evaluator
                evaluator = Evaluator(test_data=test_data)
                
                # Run comparison
                with st.spinner("Running evaluation... This may take a while."):
                    results_df, detailed_results = evaluator.compare_models(
                        selected_models, 
                        extraction_method=eval_extraction_method,
                        ingest=ingest_data
                    )
                
                st.success("Evaluation Complete!")
                
                # Display Results
                st.subheader("Results Table")
                st.dataframe(results_df.style.highlight_max(axis=0, color='lightgreen'))
                
                # Download CSV
                csv = results_df.to_csv().encode('utf-8')
                st.download_button(
                    "📥 Download Results CSV",
                    csv,
                    "evaluation_results.csv",
                    "text/csv",
                    key='download-csv'
                )
                
                # Visualization
                st.subheader("Performance Comparison")
                
                # Prepare data for chart
                chart_data = results_df.reset_index().melt('index', var_name='Metric', value_name='Score')
                chart_data.rename(columns={'index': 'Model'}, inplace=True)
                
                # Bar Chart
                chart = alt.Chart(chart_data).mark_bar().encode(
                    x=alt.X('Model', axis=alt.Axis(labelAngle=-45)),
                    y='Score',
                    color='Metric',
                    column='Metric'
                ).properties(
                    width=200
                )
                
                st.altair_chart(chart)

                # Detailed Analysis
                st.markdown("---")
                st.subheader("📝 Detailed Case Analysis")
                
                if dataset_name:
                    st.caption(f"Dataset: {dataset_name}")

                # We assume all models ran on the same test data in the same order
                if selected_models:
                    # Use the first model to iterate through test cases
                    first_model_results = detailed_results[selected_models[0]]
                    
                    for i, case in enumerate(first_model_results):
                        query = case['query']
                        ground_truth = case['ground_truth']
                        
                        with st.expander(f"Case {i+1}: {query}", expanded=False):
                            # Ground Truth Section
                            st.markdown("#### Expected Results (Ground Truth)")
                            for gt in ground_truth:
                                st.markdown(f"- 📄 `{gt['pdf_name']}` (Page {gt['page_num']})")
                            
                            st.markdown("#### Model Predictions")
                            
                            # Create columns for side-by-side comparison
                            cols = st.columns(len(selected_models))
                            
                            for idx, model_name in enumerate(selected_models):
                                model_res = detailed_results[model_name][i]
                                retrieved = model_res['retrieved']
                                metrics = model_res['metrics']
                                
                                with cols[idx]:
                                    st.markdown(f"**{model_name}**")
                                    # Color code metrics
                                    r_color = "green" if metrics['recall'] == 1.0 else "orange" if metrics['recall'] > 0 else "red"
                                    st.markdown(f"Recall: :{r_color}[{metrics['recall']:.2f}] | MRR: {metrics['mrr']:.2f}")
                                    
                                    for r in retrieved:
                                        # Check if relevant
                                        is_relevant = any(
                                            gt['pdf_name'] == r['pdf_name'] and gt['page_num'] == r['page_num'] 
                                            for gt in ground_truth
                                        )
                                        icon = "✅" if is_relevant else "❌"
                                        
                                        st.markdown(f"{icon} `{r['pdf_name']}` (p.{r['page_num']})")
                                        st.caption(f"Score: {r['score']:.4f}")
                                        
                                        # Show text snippet if available
                                        if r.get('text'):
                                            with st.expander("View Text"):
                                                st.text(r['text'])
                
            except Exception as e:
                st.error(f"Evaluation failed: {str(e)}")
                logger.error(f"Evaluation error: {e}")
