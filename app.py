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

if 'uploader_key' not in st.session_state:
    st.session_state.uploader_key = 0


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
        
    except Exception as e:
        st.error(f"Error loading stats: {e}")
    
    st.markdown("---")
    
    # Available models info
    st.subheader("Available Models")
    
    current_model = st.session_state.system.config.model_name
    
    # Multimodal Section
    st.caption("Multimodal Models")
    for model_name in ModelRegistry.get_multimodal_models():
        spec = ModelRegistry.get_model_spec(model_name)
        active = "✅ " if model_name == current_model else ""
        with st.expander(f"{active}{model_name}"):
            st.caption(spec.description)
            
    # Text Section
    st.write("")
    st.caption("Text-based Models")
    for model_name in ModelRegistry.get_text_models():
        spec = ModelRegistry.get_model_spec(model_name)
        active = "✅ " if model_name == current_model else ""
        with st.expander(f"{active}{model_name}"):
            st.caption(spec.description)


# ============================================================================
# Main Content
# ============================================================================

st.title("📚 PDF Embedding-Based Retrieval System")
st.markdown("Upload PDFs and search through them using semantic similarity")

# Create tabs
tab1, tab2, tab3 = st.tabs(["� Document Management", "🔍 Search", "📊 Evaluation"])

# ============================================================================
# Tab 1: Document Management
# ============================================================================

with tab1:
    st.header("Document Management")
    
    # 1. Upload Section
    st.subheader("1. Upload New Documents")
    st.markdown("Upload PDF files to the library.")
    
    if "upload_success" in st.session_state:
        st.success(st.session_state.upload_success)
        del st.session_state.upload_success

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=['pdf'],
        accept_multiple_files=True,
        help="Select one or more PDF files to upload",
        key=f"uploader_{st.session_state.uploader_key}"
    )
    
    if uploaded_files:
        if st.button("Upload to Library", type="primary"):
            for uploaded_file in uploaded_files:
                file_path = st.session_state.system.config.pdfs_dir / uploaded_file.name
                with open(file_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
            
            st.session_state.upload_success = f"Successfully uploaded {len(uploaded_files)} files."
            st.session_state.uploader_key += 1
            st.rerun()

    # 2. Managed Documents Section
    st.markdown("---")
    st.subheader("2. Library & Processing")
    
    status_data = st.session_state.system.get_document_status()
    
    if not status_data:
        st.info("No documents found in the system.")
    else:
        # --- Bulk Processing Actions ---
        with st.expander("⚙️ Bulk Processing", expanded=True):
            # File Selection
            all_filenames = [d['filename'] for d in status_data]
            selected_files = st.multiselect("Select Documents to Process", all_filenames)
            
            if selected_files:
                p_col1, p_col2 = st.columns(2)
                
                # Text Pipeline
                with p_col1:
                    st.markdown("#### Text Pipeline")
                    text_method = st.selectbox("Extraction Method", 
                                             ["pymupdf", "tesseract", "rapidocr", "docling"],
                                             key="bulk_text_method")
                    
                    text_models = st.multiselect("Target Text Models", 
                                               ModelRegistry.get_text_models(),
                                               default=ModelRegistry.get_text_models()[:1],
                                               key="bulk_text_models")
                    
                    if st.button("Run Text Pipeline"):
                        progress = st.progress(0)
                        status_msg = st.empty()
                        
                        try:
                            total_steps = len(selected_files) * (1 + len(text_models)) # Extract + Embed per model
                            current_step = 0
                            
                            for pdf in selected_files:
                                pdf_path = str(st.session_state.system.config.pdfs_dir / pdf)
                                
                                # 1. Extract (Cached)
                                status_msg.text(f"Extracting text from {pdf} using {text_method}...")
                                chunks = st.session_state.system.extract_text(pdf_path, text_method)
                                current_step += 1
                                progress.progress(current_step / total_steps)
                                
                                # 2. Embed
                                if chunks:
                                    for model in text_models:
                                        status_msg.text(f"Generating index for {pdf} with {model}...")
                                        st.session_state.system.generate_text_index(pdf, chunks, model)
                                        current_step += 1
                                        progress.progress(current_step / total_steps)
                            
                            st.success("Text pipeline completed successfully!")
                            st.rerun()
                            
                        except Exception as e:
                            st.error(f"Error in text pipeline: {e}")
                            logger.error(f"Text pipeline failed: {e}")
                
                # Multimodal Pipeline
                with p_col2:
                    st.markdown("#### Multimodal Pipeline")
                    multi_models = st.multiselect("Target Multimodal Models", 
                                                ModelRegistry.get_multimodal_models(),
                                                key="bulk_multi_models")
                    
                    if st.button("Run Multimodal Pipeline"):
                        progress = st.progress(0)
                        status_msg = st.empty()
                        
                        try:
                            total_steps = len(selected_files) * len(multi_models)
                            current_step = 0
                            
                            for pdf in selected_files:
                                pdf_path = str(st.session_state.system.config.pdfs_dir / pdf)
                                
                                for model in multi_models:
                                    status_msg.text(f"Processing {pdf} with {model}...")
                                    st.session_state.system.run_multimodal_pipeline(pdf_path, model)
                                    current_step += 1
                                    progress.progress(current_step / total_steps)
                            
                            st.success("Multimodal pipeline completed successfully!")
                            st.rerun()
                            
                        except Exception as e:
                            st.error(f"Error in multimodal pipeline: {e}") 
                            logger.error(f"Multimodal pipeline failed: {e}")

        st.markdown("---")
        
        # --- List of Documents Header ---
        h_col1, h_col2 = st.columns([4, 1])
        with h_col1:
            st.markdown("#### Document List")
        with h_col2:
            if st.button("🗑️ Clear All", type="secondary", help="Delete ALL documents and data"):
                st.session_state.confirm_clear_all = True
        
        if st.session_state.get('confirm_clear_all', False):
            st.warning("⚠️ Are you sure you want to delete ALL documents and indices? This cannot be undone.")
            col_yes, col_no = st.columns(2)
            with col_yes:
                if st.button("Yes, Delete Everything", type="primary"):
                    # Reuse the same logic as the sidebar button or iterate delete_document
                    try:
                        import shutil
                        for dir_path in [st.session_state.system.config.embeddings_dir.parent, 
                                       st.session_state.system.config.metadata_dir.parent,
                                       st.session_state.system.config.pdfs_dir]:
                             # We need to be careful not to delete the root 'data' folder, 
                             # just contents of pdfs, embeddings, metadata.
                             # Actually system.delete_document loop is safer but slower.
                             # Let's use the bulk delete logic similar to the sidebar one
                             if dir_path.exists():
                                 # Re-create structure
                                 shutil.rmtree(dir_path)
                                 dir_path.mkdir(parents=True)
                        
                        # Also clear cache
                        cache_dir = Path("data/cache")
                        if cache_dir.exists():
                             shutil.rmtree(cache_dir)
                             cache_dir.mkdir(parents=True)

                        st.session_state.system.retrieval.pdf_embeddings.clear()
                        st.session_state.system.retrieval.pdf_metadata.clear()
                        
                        st.session_state.confirm_clear_all = False
                        st.success("All data cleared!")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error clearing data: {e}")
            
            with col_no:
                if st.button("Cancel"):
                     st.session_state.confirm_clear_all = False
                     st.rerun()

        text_models_list = ModelRegistry.get_text_models()
        multi_models_list = ModelRegistry.get_multimodal_models()
        
        for item in status_data:
            # Document Box
            with st.container(border=True):
                col1, col2 = st.columns([5, 1])
                
                with col1:
                    st.markdown(f"#### 📄 {item['filename']}")
                    
                    # Meta info line
                    stats_parts = [f"**Size:** {item['size_mb']} MB"]
                    if item['page_count']:
                        stats_parts.append(f"**Pages:** {item['page_count']}")
                        
                    # Quick status summary
                    idx_count = sum(1 for m in (text_models_list + multi_models_list) if item.get(m))
                    total_models = len(text_models_list) + len(multi_models_list)
                    stats_parts.append(f"**Indices:** {idx_count}/{total_models}")
                    
                    st.caption(" • ".join(stats_parts))

                with col2:
                    st.write("") # Spacer
                    if st.button("🗑️", key=f"del_{item['filename']}", help=f"Delete {item['filename']}"):
                        st.session_state.system.delete_document(item['filename'])
                        st.success("Deleted")
                        st.rerun()

                # Dropdown for details
                with st.expander("Show Index Details"):
                    e_col1, e_col2 = st.columns(2)
                    
                    with e_col1:
                        st.markdown("**Multimodal Pipelines**")
                        for m in multi_models_list:
                            is_indexed = item.get(m, False)
                            icon = "✅" if is_indexed else "⚪"
                            st.markdown(f"{icon} `{m}`")
                    
                    with e_col2:
                        st.markdown("**Text Pipelines**")
                        for m in text_models_list:
                            is_indexed = item.get(m, False)
                            icon = "✅" if is_indexed else "⚪"
                            st.markdown(f"{icon} `{m}`")
            
            # Add small spacing
            st.write("")


# ============================================================================
# Tab 2: Search
# ============================================================================

with tab2:
    st.header("Search Indexed PDFs")
    
    # --- Configuration Section ---
    col_cfg1, col_cfg2 = st.columns(2)
        
    def format_model_name(name):
        spec = ModelRegistry.get_model_spec(name)
        prefix = "[Multi]" if spec.is_multimodal else "[Text] "
        return f"{prefix} {name}"

    with col_cfg1:
        # Model Selection
        pipeline_filter = st.radio(
            "Pipeline Type",
            ["All", "Text-based", "Multimodal"],
            horizontal=True,
            help="Filter models by pipeline type"
        )
        
        all_models = ModelRegistry.list_models()
        if pipeline_filter == "Text-based":
            available_models = ModelRegistry.get_text_models()
        elif pipeline_filter == "Multimodal":
            available_models = ModelRegistry.get_multimodal_models()
        else:
            available_models = all_models

        # Ensure current model is valid
        current_model = st.session_state.system.config.model_name
        
        index = 0
        if current_model in available_models:
            index = available_models.index(current_model)
        
        selected_model = st.selectbox(
            "Select Model", 
            available_models,
            index=index,
            format_func=format_model_name,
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
    
    # --- Status Overview ---
    st.info("ℹ️ Evaluation runs on available indices. Ensure you have processed the documents in the Document Management tab first.")
    
    status_data = st.session_state.system.get_document_status()
    if status_data:
         with st.expander("Current Index Coverage"):
             all_docs = {d['filename'] for d in status_data}
             
             col_cov1, col_cov2 = st.columns(2)
             
             with col_cov1:
                 st.markdown("**Text Models**")
                 for m in ModelRegistry.get_text_models():
                     count = sum(1 for d in status_data if d.get(m))
                     st.text(f"{m}: {count}/{len(all_docs)} docs")
                     
             with col_cov2:
                 st.markdown("**Multimodal Models**")
                 for m in ModelRegistry.get_multimodal_models():
                     count = sum(1 for d in status_data if d.get(m))
                     st.text(f"{m}: {count}/{len(all_docs)} docs")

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
    
    available_models = ModelRegistry.list_models()
    
    selected_models = st.multiselect(
        "Select Models to Evaluate",
        options=available_models,
        default=[available_models[0]] if available_models else []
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
                with st.spinner("Running evaluation... This uses existing indices."):
                    results_df, detailed_results = evaluator.compare_models(
                        selected_models, 
                        extraction_method="pymupdf", # Not utilized when ingest=False
                        ingest=False # FORCE FALSE: Use existing indices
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
