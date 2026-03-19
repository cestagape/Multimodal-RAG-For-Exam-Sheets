#http://localhost:8501

import streamlit as st
import shutil
import logging
import json
import pandas as pd
import altair as alt
from pathlib import Path
import warnings
import time

from src import PDFRetrievalSystem
from src.evaluator import Evaluator
from src.model_registry import ModelRegistry
from src.config import Config
from src.ui_utils import get_pdf_cover, get_base64_pdf, get_pdf_page_image

warnings.filterwarnings('ignore', message='.*ScriptRunContext.*')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _highlight_max_contrast(column: pd.Series):
    if not pd.api.types.is_numeric_dtype(column):
        return [""] * len(column)
    is_max = column == column.max()
    return [
        "background-color: #1f7a3d; color: #ffffff; font-weight: 700;"
        if flag
        else "background-color: #111827; color: #e5e7eb;"
        for flag in is_max
    ]


def style_eval_results_table(df: pd.DataFrame):
    if df is None or df.empty:
        return df

    numeric_cols = list(df.select_dtypes(include="number").columns)

    styler = (
        df.style
        .format({col: "{:.4f}" for col in numeric_cols})
        .set_table_styles([
            {"selector": "th", "props": [("color", "#f9fafb"), ("font-weight", "700")]},
            {"selector": "td", "props": [("padding", "0.35rem 0.55rem")]},
        ])
    )

    if numeric_cols:
        styler = styler.apply(_highlight_max_contrast, axis=0, subset=numeric_cols)

    return styler

# -----------------------------------------------------------------------------
# Configuration & CSS
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="PDF Search",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* Global Styles */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    
    /* --------------------------------------------------------------------- */
    /* Sidebar Styling                                                       */
    /* --------------------------------------------------------------------- */
    
    /* Dark professional background for sidebar */
    section[data-testid="stSidebar"] {
        background-color: #0e1117; 
        border-right: 1px solid #2b2b2b;
    }
    
    /* Sidebar Title and Text */
    section[data-testid="stSidebar"] h1, 
    section[data-testid="stSidebar"] h2, 
    section[data-testid="stSidebar"] h3, 
    section[data-testid="stSidebar"] span, 
    section[data-testid="stSidebar"] label, 
    section[data-testid="stSidebar"] p {
        color: #e0e0e0 !important;
    }
    
    /* Navigation Radio Buttons -> Clickable Boxes */
    
    /* 1. Hide the standard radio circle */
    [data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {
        display: none !important;
    }
    
    /* 2. Style the label container as a box */
    [data-testid="stSidebar"] [role="radiogroup"] label {
        display: flex;
        width: 100%;
        padding: 12px 16px;
        margin-bottom: 8px;
        background-color: #262730;
        border: 1px solid #404040;
        border-radius: 6px;
        cursor: pointer;
        transition: all 0.2s ease-in-out;
    }
    
    /* 3. Hover State */
    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background-color: #363945;
        border-color: #606060;
    }
    
    /* 4. Active/Selected State */
    /* Note: :has() is supported in modern browsers (Chrome 105+, Safari 15.4+, Firefox 121+) */
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        background-color: #FF4B4B; /* Streamlit Primary Color or Custom */
        border-color: #FF4B4B;
    }
    
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {
        color: white !important;
        font-weight: 600;
    }

    /* --------------------------------------------------------------------- */
    /* Card Style for Search Results                                         */
    /* --------------------------------------------------------------------- */
    .search-card {
        background-color: white;
        padding: 1.5rem;
        border-radius: 8px;
        box-shadow: 0 2px 5px rgba(0,0,0,0.05);
        margin-bottom: 1rem;
        border: 1px solid #e0e0e0;
        transition: transform 0.2s;
    }
    .search-card:hover {
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
        border-color: #d0d0d0;
    }
    
    /* Typography */
    .card-title {
        font-size: 1.25rem;
        font-weight: 600;
        color: #1E1E1E;
        margin-bottom: 0.5rem;
        display: block;
        text-decoration: none;
    }
    .card-meta {
        font-size: 0.85rem;
        color: #666;
        margin-bottom: 0.75rem;
    }
    .card-content {
        font-size: 0.95rem;
        color: #333;
        line-height: 1.5;
        background-color: #f8f9fa;
        padding: 0.75rem;
        border-radius: 4px;
        border-left: 3px solid #ff4b4b;
    }
    
    /* Sidebar Tweaks Override */
    [data-testid="stSidebar"] {
        padding-top: 20px;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# System Initialization
# -----------------------------------------------------------------------------
def initialize_system(model_name=None, extraction_method=None, load_existing=False):
    """Initialize the backend retrieval system"""
    config = Config(model_name=model_name, text_extraction_method=extraction_method) if model_name else Config()
    system = PDFRetrievalSystem(config)
    system._existing_data_loaded = False
    if load_existing:
        try:
            system.load_all_pdfs()
            logger.info(f"Loaded existing PDFs for {config.model_name}")
            system._existing_data_loaded = True
        except Exception as e:
            logger.warning(f"No existing PDFs to load: {e}")
    return system

if 'system' not in st.session_state:
    st.session_state.system = initialize_system(load_existing=False)

if 'uploader_key' not in st.session_state:
    st.session_state.uploader_key = 0

# -----------------------------------------------------------------------------
# Navigation & Sidebar
# -----------------------------------------------------------------------------
with st.sidebar:
    st.title("Search System")
    
    nav_options = {
        "Search": "🔍 Search",
        "Document Management": "📂 Documents",
        "Evaluation": "📊 Evaluation"
    }
    
    selected_page = st.radio(
        "Navigation", 
        list(nav_options.keys()), 
        format_func=lambda x: nav_options[x],
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    st.caption("v1.0.0 | PDF-VL-Search")

# -----------------------------------------------------------------------------
# Page: Search
# -----------------------------------------------------------------------------
def render_search():
    # Top Search Bar
    st.markdown("### 🔎 Search Library")
    
    search_query = st.text_input(
        "Search",
        placeholder="Search for concepts, definitions, or specific content...",
        label_visibility="collapsed",
        key="main_search"
    )
    
    st.write("") # Spacer

    col_filters, col_results = st.columns([1, 4])

    with col_filters:
        st.markdown("**Filters & Options**")
        
        # Sort Configuration
        sort_by = st.selectbox("Sort by", ["Relevance", "Name A-Z", "Name Z-A", "Page Number"])
        
        # Result Count
        top_k = st.slider("Max Results", 1, 20, 5)
        
        # Preview Quality
        if not hasattr(st.session_state.system.config, 'preview_dpi'):
            st.session_state.system.config.preview_dpi = 100
            
        preview_dpi = st.select_slider(
            "Preview Quality (DPI)", 
            options=[72, 100, 150, 200, 300], 
            value=st.session_state.system.config.preview_dpi
        )
        st.session_state.system.config.preview_dpi = preview_dpi
        
        # Model Configuration (Quick Switch)
        st.markdown("---")
        st.markdown("**Model Config**")
        
        current_model = st.session_state.system.config.model_name
        all_models = ModelRegistry.list_models()
        
        # Filter logic purely for UI (simplified from original)
        selected_model = st.selectbox(
            "Embedding Model", 
            all_models,
            index=all_models.index(current_model) if current_model in all_models else 0,
            help="Switching models requires re-indexing if not already cached."
        )
        
        # Text Extraction (simplified)
        extraction_options = ["pymupdf", "tesseract", "rapidocr", "docling"]
        current_extract = st.session_state.system.config.text_extraction_method
        if current_extract not in extraction_options:
            current_extract = extraction_options[0]
            
        is_multimodal = False
        try:
            is_multimodal = ModelRegistry.get_model_spec(selected_model).is_multimodal
        except: 
            pass

        selected_extraction = st.selectbox(
            "Text Extraction",
            extraction_options,
            index=extraction_options.index(current_extract),
            disabled=is_multimodal
        )

        # Trigger reload if needed
        if (selected_model != current_model or 
           (not is_multimodal and selected_extraction != current_extract)):
            with st.spinner(f"Switching to {selected_model}..."):
                st.session_state.system = initialize_system(selected_model, selected_extraction, load_existing=True)
                st.rerun()

    with col_results:
        if not search_query.strip():
            st.info("Start typing in the search bar to find documents.")
            
            # Show random suggestions or recent docs could go here
            return

        try:
            # Dynamic Status Updates
            system = st.session_state.system

            # Load indexed data lazily on first actual search for current system
            if not getattr(system, '_existing_data_loaded', False):
                with st.spinner("Loading existing index data..."):
                    try:
                        system.load_all_pdfs()
                        logger.info(f"Loaded existing PDFs for {system.config.model_name}")
                    except Exception as e:
                        logger.warning(f"No existing PDFs to load: {e}")
                    finally:
                        system._existing_data_loaded = True
            
            # 1. Model Loading
            if hasattr(system.embedding_gen, 'model') and system.embedding_gen.model is None:
                with st.spinner(f"Loading {system.config.model_name} model..."):
                    system.embedding_gen.load_model()
            
            # 2. Index Optimization (Text Mode Only)
            if system.mode == "text":
                if system.retrieval._dirty or system.retrieval._global_embeddings is None:
                    with st.spinner("Optimizing search index..."):
                        system.retrieval._rebuild_index()

            with st.spinner("Searching..."):
                results = system.search(search_query, top_k=top_k*2) # Fetch more for potential sorting
                
                # Client-side processing
                if not results:
                    st.warning("No matches found.")
                    return

                # Sort Logic
                if sort_by == "Name A-Z":
                    results.sort(key=lambda x: x['pdf_name'])
                elif sort_by == "Name Z-A":
                    results.sort(key=lambda x: x['pdf_name'], reverse=True)
                elif sort_by == "Page Number":
                    results.sort(key=lambda x: (x['pdf_name'], x['page_num']))
                else: # Relevance
                    results.sort(key=lambda x: x['score'], reverse=True)
                
                # Limit after sort
                display_results = results[:top_k]
                
                st.markdown(f"Found **{len(results)}** matches (Showing top {len(display_results)})")
                
                for idx, res in enumerate(display_results):
                    pdf_path = st.session_state.system.config.pdfs_dir / res['pdf_name']
                    
                    # Layout for single result card
                    with st.container():
                        # We use standard columns inside container to place content
                        
                        r_col1, r_col2 = st.columns([4, 1])
                        
                        with r_col1:
                            st.markdown(f"#### {res['pdf_name']}")
                            st.caption(f"Page {res['page_num']} • Score: {res['score']:.4f}")
                            
                            # Content Snippet
                            if res.get('text'):
                                text_content = res['text']
                                snippet = text_content[:400] + "..." if len(text_content) > 400 else text_content
                                st.markdown(f">{snippet}")
                            else:
                                st.markdown("*[Visual content match]*")
                            
                            # Actions
                            st.write("")
                            b64_pdf = get_base64_pdf(str(pdf_path))
                            if b64_pdf:
                                href = f'<a href="{b64_pdf}" target="_blank" class="card-title" style="color:#FF4B4B; font-size:0.9rem;">📄 Open PDF (Page {res["page_num"]})</a>'
                                st.markdown(href, unsafe_allow_html=True)

                        with r_col2:
                            # Thumbnail
                            dpi = st.session_state.system.config.preview_dpi
                            page_img = get_pdf_page_image(str(pdf_path), res['page_num'], dpi=dpi)
                            if page_img:
                                st.image(page_img, use_container_width=True)
                            else:
                                st.markdown("🖼️ No Preview")
                        
                        st.divider()

        except Exception as e:
            st.error(f"Search error: {e}")

# -----------------------------------------------------------------------------
# Page: Document Management
# -----------------------------------------------------------------------------
def render_management():
    st.header("📂 Document Management")
    
    # System Stats
    try:
        if hasattr(st.session_state.system, 'storage'):
            # Count actual PDF files in the pdfs directory
            pdf_files = list(st.session_state.system.config.pdfs_dir.glob("*.pdf"))
            
            # Use indexed metadata for page count (only reflects what's loaded)
            total_pages = 0
            if hasattr(st.session_state.system.retrieval, 'pdf_metadata'):
                 # It's safer to sum all values in the dict, as get_all_pdfs might filter by model
                 total_pages = sum(len(pages) for pages in st.session_state.system.retrieval.pdf_metadata.values())
            
            col1, col2 = st.columns(2)
            col1.metric("PDFs", len(pdf_files))
            col2.metric("Pages", total_pages)
            
    except Exception as e:
        st.error(f"Error loading stats: {e}")
    
    st.markdown("---")
    
    # Pre-fetch status for use in columns
    status_data = st.session_state.system.get_document_status()

    # Create two columns for Upload and Processing
    col_upload, col_process = st.columns(2)

    # --- Column 1: Upload ---
    with col_upload:
        st.subheader("Upload")
        if "upload_success" in st.session_state:
            st.success(st.session_state.upload_success)
            del st.session_state.upload_success

        uploaded_files = st.file_uploader(
            "Choose PDF files",
            type=['pdf'],
            accept_multiple_files=True,
            key=f"uploader_{st.session_state.uploader_key}"
        )
        
        if uploaded_files:
            if st.button("Add to Library", type="primary"):
                count = 0
                for uploaded_file in uploaded_files:
                    file_path = st.session_state.system.config.pdfs_dir / uploaded_file.name
                    with open(file_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    count += 1
                
                st.session_state.upload_success = f"Successfully uploaded {count} files."
                st.session_state.uploader_key += 1
                st.rerun()

    # --- Column 2: Bulk Processing ---
    with col_process:
        st.subheader("Processing")
        if not status_data:
            st.info("No documents found.")
        else:
            all_filenames = [d['filename'] for d in status_data]
            selected_files = st.multiselect("Select Documents", all_filenames)
            
            if selected_files:
                # Compact Tab layout for pipelines to save space
                p_tab1, p_tab2, p_tab3 = st.tabs(["🅰️ Text", "🖼️ Multimodal", "🔬 VLM"])
                
                with p_tab1:
                    text_method = st.selectbox("Method", ["pymupdf", "tesseract", "rapidocr", "docling"], key="bulk_text_method")
                    text_models = st.multiselect("Models", ModelRegistry.get_text_models(), 
                                               default=ModelRegistry.get_text_models()[:1] if ModelRegistry.get_text_models() else [],
                                               key="bulk_text_models")
                    
                    if st.button("Run Text", key="btn_run_text"):
                        progress = st.progress(0)
                        status_msg = st.empty()
                        try:
                            total_steps = len(selected_files) * (1 + len(text_models))
                            current_step = 0
                            for pdf in selected_files:
                                pdf_path = str(st.session_state.system.config.pdfs_dir / pdf)
                                status_msg.text(f"Extracting {pdf}...")
                                chunks = st.session_state.system.extract_text(pdf_path, text_method)
                                current_step += 1
                                progress.progress(current_step / total_steps)
                                if chunks:
                                    for model in text_models:
                                        status_msg.text(f"Indexing {pdf}...")
                                        st.session_state.system.generate_text_index(pdf, chunks, model)
                                        current_step += 1
                                        progress.progress(current_step / total_steps)
                            st.success("Done!")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Error: {e}")

                with p_tab2:
                    multi_models = st.multiselect("Models", ModelRegistry.get_multimodal_models(), key="bulk_multi_models")
                    if st.button("Run Multimodal", key="btn_run_multimodal"):
                        if not multi_models:
                            st.warning("Select a model.")
                        else:
                            progress = st.progress(0)
                            status_msg = st.empty()
                            try:
                                total_steps = len(selected_files) * len(multi_models)
                                current_step = 0
                                for pdf in selected_files:
                                    pdf_path = str(st.session_state.system.config.pdfs_dir / pdf)
                                    for model in multi_models:
                                        status_msg.text(f"Processing {pdf}...")
                                        st.session_state.system.run_multimodal_pipeline(pdf_path, model)
                                        current_step += 1
                                        progress.progress(current_step / total_steps)
                                st.success("Done!")
                                st.rerun()
                            except Exception as e:
                                st.error(f"Error: {e}")

                with p_tab3:
                    vlm_models = st.multiselect("Models", ModelRegistry.get_vlm_models(), key="bulk_vlm_models")
                    if st.button("Run VLM", key="btn_run_vlm"):
                        if not vlm_models:
                            st.warning("Select a model.")
                        else:
                            progress = st.progress(0)
                            status_msg = st.empty()
                            try:
                                total_steps = len(selected_files) * len(vlm_models)
                                current_step = 0
                                for pdf in selected_files:
                                    pdf_path = str(st.session_state.system.config.pdfs_dir / pdf)
                                    for model in vlm_models:
                                        status_msg.text(f"VLM processing {pdf} with {model}...")
                                        st.session_state.system.run_vlm_pipeline(pdf_path, model)
                                        current_step += 1
                                        progress.progress(current_step / total_steps)
                                st.success("Done!")
                                st.rerun()
                            except Exception as e:
                                st.error(f"Error: {e}")

    st.markdown("---")
    
    # --- Document List ---
    # Re-fetch status if needed (though we fetched earlier, it's fine)
    status_data = st.session_state.system.get_document_status()
    
    if not status_data:
        st.info("No documents in library.")
    else:
        # Document list header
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
                    try:
                        # Clear directories
                        for dir_path in [st.session_state.system.config.embeddings_dir.parent, 
                                       st.session_state.system.config.metadata_dir.parent,
                                       st.session_state.system.config.pdfs_dir]:
                             if dir_path.exists():
                                 shutil.rmtree(dir_path)
                                 dir_path.mkdir(parents=True)
                        
                        # Clear cache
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
        vlm_models_list = ModelRegistry.get_vlm_models()
        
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
                    idx_count = sum(1 for m in (text_models_list + multi_models_list + vlm_models_list) if item.get(m))
                    total_models = len(text_models_list) + len(multi_models_list) + len(vlm_models_list)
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
                    e_col1, e_col2, e_col3 = st.columns(3)

                    with e_col1:
                        st.markdown("**Text Pipelines**")
                        for m in text_models_list:
                            is_indexed = item.get(m, False)
                            icon = "✅" if is_indexed else "⚪"
                            st.markdown(f"{icon} `{m}`")

                    with e_col2:
                        st.markdown("**Multimodal Pipelines**")
                        for m in multi_models_list:
                            is_indexed = item.get(m, False)
                            icon = "✅" if is_indexed else "⚪"
                            st.markdown(f"{icon} `{m}`")

                    with e_col3:
                        st.markdown("**VLM Pipelines**")
                        for m in vlm_models_list:
                            is_indexed = item.get(m, False)
                            icon = "✅" if is_indexed else "⚪"
                            st.markdown(f"{icon} `{m}`")
            
            # Add small spacing
            st.write("")

# -----------------------------------------------------------------------------
# Page: Evaluation
# -----------------------------------------------------------------------------
def render_evaluation():
    st.header("📊 Evaluation Dashboard")

    if "dpi_analysis_result" not in st.session_state:
        st.session_state.dpi_analysis_result = None

    if "indexing_timing_result" not in st.session_state:
        st.session_state.indexing_timing_result = []

    # Temporary fixed summary table for presentation screenshots
    st.subheader("📌 Fixed Average Results (Easy/Medium/Hard)")
    st.caption("Temporary table for screenshotting. Values are fixed and averaged across the three datasets.")

    fixed_avg_df = pd.DataFrame(
        {
            "Model": [
                "sentence-transformers/all-MiniLM-L6-v2",
                "sentence-transformers/all-mpnet-base-v2",
                "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                "vidore/colpali-v1.2",
                "Qwen/Qwen2.5-VL-3B-Instruct+BAAI/bge-large-en-v1.5",
                "facebook/nougat-small+BAAI/bge-large-en-v1.5",
            ],
            "recall": [
                0.8541666667,
                0.9166666667,
                0.5208333333,
                0.9583333333,
                0.8958333333,
                0.9166666667,
            ],
            "mrr": [
                0.8750000000,
                0.9270833333,
                0.5083333333,
                0.9791666667,
                0.7743056667,
                0.8416666667,
            ],
        }
    ).set_index("Model")

    st.dataframe(
        style_eval_results_table(fixed_avg_df),
        use_container_width=True,
        height=256,
    )

    st.markdown("---")
    
    # Create two columns for configuration
    col1, col2 = st.columns(2)
    
    test_data = None
    dataset_name = "Custom Upload"
    
    # Left Column: Test Dataset
    with col1:
        st.subheader("Test Dataset")
        data_source = st.radio("Source", ["Repository", "Upload"], horizontal=True)
        
        if data_source == "Upload":
            uf = st.file_uploader("Upload JSON", type=['json'])
            if uf: 
                test_data = json.load(uf)
                dataset_name = uf.name
        else:
            td_dir = Path("data/test_data")
            if td_dir.exists():
                files = sorted([f.name for f in td_dir.glob("*.json")])
                sel = st.selectbox("Select File", files) if files else None
                if sel:
                    with open(td_dir / sel, encoding="utf-8") as f: test_data = json.load(f)
                    dataset_name = sel
    
    # Right Column: Benchmark Config
    with col2:
        st.subheader("Run Benchmark")
        target_models = st.multiselect("Models to Benchmark", ModelRegistry.list_models())
        
        st.write("") # Spacer
        run_btn = st.button("Start Benchmark", type="primary", disabled=not (test_data and target_models))
    
    st.markdown("---")

    if run_btn:
        evaluator = Evaluator(test_data=test_data)
        with st.spinner("Benchmarking..."):
            try:
                # Force ingest=False to use existing indices
                results_df, detailed_results = evaluator.compare_models(target_models, ingest=False)

                # Create columns for Table and Graph
                res_col1, res_col2 = st.columns(2)
                
                with res_col1:
                    st.subheader("Results Table")
                    st.dataframe(style_eval_results_table(results_df), use_container_width=True)
                
                with res_col2:
                    st.subheader("Performance Chart")
                    # Chart
                    chart_data = results_df.reset_index().melt('index', var_name='Metric', value_name='Score')
                    
                    # Standard grouped bar chart using xOffset (visual grouping without faceting)
                    # This scales much better in limited width columns
                    chart = alt.Chart(chart_data).mark_bar().encode(
                        x=alt.X('index', axis=alt.Axis(title=None, labelAngle=-45)),
                        y=alt.Y('Score', scale=alt.Scale(domain=[0, 1])),
                        color='Metric',
                        xOffset='Metric', # Groups bars side-by-side within the model category
                        tooltip=['index', 'Metric', 'Score']
                    )
                    st.altair_chart(chart, use_container_width=True)
                
                # Detailed Analysis
                st.markdown("---")
                st.subheader("📝 Detailed Case Analysis")
                
                if dataset_name:
                    st.caption(f"Dataset: {dataset_name}")

                # Use the first model to iterate through test cases
                if target_models:
                    first_model_name = target_models[0]
                    # The compare_models return format might key by model name if using the logic from app copy
                    # Let's verify `detailed_results` structure. 
                    # In app copy: detailed_results[model_name] is a list of results
                    
                    first_model_results = detailed_results[first_model_name]
                    
                    for i, case in enumerate(first_model_results):
                        query = case['query']
                        ground_truth = case['ground_truth']
                        
                        with st.expander(f"Case {i+1}: {query}", expanded=False):
                            st.markdown("#### Expected Results (Ground Truth)")
                            for gt in ground_truth:
                                page_info = f"(Page {gt['page_num']})" if 'page_num' in gt else ""
                                st.markdown(f"- 📄 `{gt['pdf_name']}` {page_info}")
                            
                            st.markdown("#### Model Predictions")
                            
                            # Create columns for side-by-side comparison
                            cols = st.columns(len(target_models))
                            
                            for idx, model_name in enumerate(target_models):
                                model_res = detailed_results[model_name][i]
                                retrieved = model_res['retrieved']
                                metrics = model_res['metrics']
                                
                                with cols[idx]:
                                    st.markdown(f"**{model_name}**")
                                    # Color code metrics
                                    r_val = metrics.get('recall', 0)
                                    mrr_val = metrics.get('mrr', 0)
                                    r_color = "green" if r_val == 1.0 else "orange" if r_val > 0 else "red"
                                    st.markdown(f"Recall: :{r_color}[{r_val:.2f}] | MRR: {mrr_val:.2f}")
                                    
                                    for r in retrieved:
                                        # Check if relevant
                                        is_relevant = any(
                                            gt['pdf_name'] == r['pdf_name'] and 
                                            gt.get('page_num') == r.get('page_num') 
                                            for gt in ground_truth
                                        )
                                        icon = "✅" if is_relevant else "❌"
                                        
                                        st.markdown(f"{icon} `{r['pdf_name']}` (p.{r['page_num']})")
                                        st.caption(f"Score: {r['score']:.4f}")
                
            except Exception as e:
                st.error(f"Benchmark failed: {e}")
                logger.error(f"Benchmark error: {e}", exc_info=True)

    idx_time_tab, = st.tabs(["⏱️ Indexing Time by Pipeline"])
    with idx_time_tab:
        st.caption("Benchmark indexing duration across pipeline/model combinations.")

        text_models = ModelRegistry.get_text_models()
        multimodal_models = ModelRegistry.get_multimodal_models()
        vlm_models = ModelRegistry.get_vlm_models()

        pdf_dir = Path("data/pdfs")
        available_pdfs = sorted([p.name for p in pdf_dir.glob("*.pdf")]) if pdf_dir.exists() else []

        col_idx_1, col_idx_2, col_idx_3 = st.columns(3)

        with col_idx_1:
            selected_pipeline_types = st.multiselect(
                "Pipelines",
                ["Text", "Multimodal", "VLM"],
                default=["Text", "Multimodal", "VLM"],
                key="idx_time_pipelines",
            )
            selected_pdfs = st.multiselect(
                "PDFs",
                available_pdfs,
                default=available_pdfs,
                key="idx_time_pdfs",
            )

        with col_idx_2:
            selected_dpi = st.selectbox(
                "DPI",
                [72, 100, 150, 200, 300],
                index=2,
                key="idx_time_dpi",
            )
            selected_text_methods = st.multiselect(
                "Text extraction methods",
                ["pymupdf", "tesseract", "rapidocr", "docling"],
                default=["pymupdf"],
                key="idx_time_text_methods",
            )

        with col_idx_3:
            selected_text_models = st.multiselect(
                "Text models",
                text_models,
                default=text_models[:1] if text_models else [],
                key="idx_time_text_models",
            )
            selected_multimodal_models = st.multiselect(
                "Multimodal models",
                multimodal_models,
                default=multimodal_models[:1] if multimodal_models else [],
                key="idx_time_multimodal_models",
            )
            selected_vlm_models = st.multiselect(
                "VLM models",
                vlm_models,
                default=vlm_models[:1] if vlm_models else [],
                key="idx_time_vlm_models",
            )

        pipeline_jobs = []
        if "Text" in selected_pipeline_types:
            for model_name in selected_text_models:
                for text_method in selected_text_methods:
                    pipeline_jobs.append(
                        {
                            "pipeline": "text",
                            "model_name": model_name,
                            "text_extraction_method": text_method,
                            "dpi": selected_dpi,
                        }
                    )

        if "Multimodal" in selected_pipeline_types:
            for model_name in selected_multimodal_models:
                pipeline_jobs.append(
                    {
                        "pipeline": "multimodal",
                        "model_name": model_name,
                        "text_extraction_method": None,
                        "dpi": selected_dpi,
                    }
                )

        if "VLM" in selected_pipeline_types:
            for model_name in selected_vlm_models:
                pipeline_jobs.append(
                    {
                        "pipeline": "vlm",
                        "model_name": model_name,
                        "text_extraction_method": None,
                        "dpi": selected_dpi,
                    }
                )

        run_index_timing = st.button(
            "Run indexing timing",
            key="idx_time_run_btn",
            type="primary",
            disabled=not selected_pdfs or not pipeline_jobs,
        )

        if run_index_timing:
            results = []
            total_runs = len(selected_pdfs) * len(pipeline_jobs)
            completed_runs = 0
            progress_bar = st.progress(0)
            progress_text = st.empty()

            for pdf_name in selected_pdfs:
                pdf_path = pdf_dir / pdf_name
                for job in pipeline_jobs:
                    completed_runs += 1
                    progress_text.write(
                        f"Running {completed_runs}/{total_runs}: {job['pipeline']} | {job['model_name']} | {pdf_name}"
                    )

                    status = "success"
                    error = ""
                    start_time = time.perf_counter()

                    try:
                        config = Config(
                            model_name=job["model_name"],
                            text_extraction_method=job["text_extraction_method"] or "pymupdf",
                            dpi=job["dpi"],
                        )
                        system = PDFRetrievalSystem(config)
                        system.process_pdf(str(pdf_path))
                    except Exception as exc:
                        status = "failed"
                        error = str(exc)

                    elapsed_seconds = round(time.perf_counter() - start_time, 4)

                    results.append(
                        {
                            "pdf_name": pdf_name,
                            "pipeline": job["pipeline"],
                            "model_name": job["model_name"],
                            "text_extraction_method": job["text_extraction_method"],
                            "dpi": job["dpi"],
                            "status": status,
                            "error": error,
                            "elapsed_seconds": elapsed_seconds,
                        }
                    )

                    progress_bar.progress(completed_runs / total_runs)

            st.session_state["indexing_timing_result"] = results
            progress_text.write(f"Completed {completed_runs}/{total_runs} runs.")

        timing_result = st.session_state.get("indexing_timing_result", [])
        if timing_result:
            detailed_df = pd.DataFrame(timing_result)
            st.subheader("Detailed results")
            st.dataframe(detailed_df, use_container_width=True)

            summary_df = detailed_df.copy()
            summary_df["is_failure"] = (summary_df["status"] != "success").astype(int)
            summary_df = (
                summary_df
                .groupby(["pipeline", "model_name", "text_extraction_method", "dpi"], dropna=False, as_index=False)
                .agg(
                    runs=("elapsed_seconds", "count"),
                    avg_seconds=("elapsed_seconds", "mean"),
                    min_seconds=("elapsed_seconds", "min"),
                    max_seconds=("elapsed_seconds", "max"),
                    failures=("is_failure", "sum"),
                )
            )
            summary_df["avg_seconds"] = summary_df["avg_seconds"].round(4)
            summary_df["min_seconds"] = summary_df["min_seconds"].round(4)
            summary_df["max_seconds"] = summary_df["max_seconds"].round(4)

            st.subheader("Summary")
            st.dataframe(summary_df, use_container_width=True)

            chart_df = summary_df.sort_values("avg_seconds", ascending=False)
            chart_df["label"] = chart_df.apply(
                lambda row: f"{row['pipeline']} | {row['model_name']} | {row['text_extraction_method'] or 'n/a'}",
                axis=1,
            )

            avg_chart = (
                alt.Chart(chart_df)
                .mark_bar()
                .encode(
                    x=alt.X("label:N", sort="-y", title="Pipeline | Model | Text Extraction"),
                    y=alt.Y("avg_seconds:Q", title="Average seconds"),
                    color=alt.Color("pipeline:N", title="Pipeline"),
                    tooltip=[
                        "pipeline",
                        "model_name",
                        "text_extraction_method",
                        "dpi",
                        "runs",
                        "failures",
                        alt.Tooltip("avg_seconds:Q", format=".4f"),
                        alt.Tooltip("min_seconds:Q", format=".4f"),
                        alt.Tooltip("max_seconds:Q", format=".4f"),
                    ],
                )
                .properties(height=360)
            )
            st.altair_chart(avg_chart, use_container_width=True)
        else:
            st.info("Run indexing timing to see detailed and summary results.")

    # --- Advanced: DPI Analysis ---
    st.markdown("---")
    st.subheader("🔬 Advanced: Multimodal DPI Sensitivity")
    st.info("Analyze how image resolution (DPI) affects retrieval performance for multimodal models. Note: This will create separate indices for each DPI setting.")
    
    col_dpi1, col_dpi2 = st.columns(2)
    
    with col_dpi1:
        # Filter for multimodal models only
        multimodal_models = ModelRegistry.get_multimodal_models()
        target_model_dpi = st.selectbox("Select Multimodal Model", multimodal_models, key="dpi_model_select")
        
        dpi_options = [72, 100, 150, 200, 300]
        selected_dpis = st.multiselect("Select DPIs to Test", dpi_options, default=[72, 150], key="dpi_select")
        
    with col_dpi2:
        st.write("") # Spacer
        st.write("") # Spacer
        run_dpi_btn = st.button("Run DPI Analysis", type="primary", disabled=not (test_data and target_model_dpi and selected_dpis), key="btn_run_dpi")
        
    if run_dpi_btn:
        evaluator = Evaluator(test_data=test_data)
        with st.spinner(f"Running DPI Analysis for {target_model_dpi}... This may take a while to process images."):
            try:
                # Run Evaluation
                results_df, detailed_results = evaluator.evaluate_dpi_variants(target_model_dpi, selected_dpis)
                st.session_state.dpi_analysis_result = {
                    "model": target_model_dpi,
                    "selected_dpis": list(selected_dpis),
                    "dataset_name": dataset_name,
                    "results_df": results_df,
                    "detailed_results": detailed_results,
                }

            except Exception as e:
                st.error(f"DPI Analysis failed: {e}")
                logger.error(f"DPI Analysis error: {e}", exc_info=True)

    dpi_result = st.session_state.get("dpi_analysis_result")
    if dpi_result:
        results_df = dpi_result["results_df"]
        detailed_results = dpi_result["detailed_results"]
        selected_dpis = dpi_result["selected_dpis"]
        target_model_dpi = dpi_result["model"]
        dataset_name_for_result = dpi_result.get("dataset_name")

        if results_df is None or results_df.empty:
            st.warning("No DPI results available. Ensure PDFs exist in data/pdfs and run the analysis again.")
            return

        st.success("Analysis Complete!")

        # Create columns for Table and Graph
        res_col1, res_col2 = st.columns(2)

        with res_col1:
            st.subheader("Results Table")
            st.dataframe(style_eval_results_table(results_df), use_container_width=True)

        with res_col2:
            st.subheader("Performance Chart")
            chart_data = results_df.reset_index().melt('DPI', var_name='Metric', value_name='Score')

            chart = alt.Chart(chart_data).mark_line(point=True).encode(
                x=alt.X('DPI', axis=alt.Axis(title='Image Resolution (DPI)')),
                y=alt.Y('Score', scale=alt.Scale(domain=[0, 1.0])),
                color='Metric',
                tooltip=['DPI', 'Metric', 'Score']
            ).properties(
                title=f"Performance vs DPI: {target_model_dpi}"
            )
            st.altair_chart(chart, use_container_width=True)

        # Detailed Analysis
        st.markdown("---")
        st.subheader("📝 Detailed Case Analysis")

        if dataset_name_for_result:
            st.caption(f"Dataset: {dataset_name_for_result}")

        available_dpis = [dpi for dpi in selected_dpis if dpi in detailed_results and detailed_results[dpi]]
        if not available_dpis:
            st.info("No per-case details available for the selected DPIs.")
            return

        first_dpi = available_dpis[0]
        first_dpi_results = detailed_results[first_dpi]

        for i, case in enumerate(first_dpi_results):
            query = case['query']
            ground_truth = case['ground_truth']

            with st.expander(f"Case {i+1}: {query}", expanded=False):
                st.markdown("#### Expected Results")
                for gt in ground_truth:
                    page_info = f"(Page {gt['page_num']})" if 'page_num' in gt else ""
                    st.markdown(f"- 📄 `{gt['pdf_name']}` {page_info}")

                st.markdown("#### Model Predictions by DPI")

                cols = st.columns(len(available_dpis))

                for idx, dpi in enumerate(available_dpis):
                    dpi_case_results = detailed_results.get(dpi, [])
                    if i >= len(dpi_case_results):
                        continue

                    dpi_res = dpi_case_results[i]
                    retrieved = dpi_res['retrieved']
                    metrics = dpi_res['metrics']

                    with cols[idx]:
                        st.markdown(f"**{dpi} DPI**")
                        r_val = metrics.get('recall', 0)
                        mrr_val = metrics.get('mrr', 0)
                        r_color = "green" if r_val == 1.0 else "orange" if r_val > 0 else "red"
                        st.markdown(f"Recall: :{r_color}[{r_val:.2f}] | MRR: {mrr_val:.2f}")

                        for r in retrieved:
                            is_relevant = any(
                                gt['pdf_name'] == r['pdf_name'] and
                                gt.get('page_num') == r.get('page_num')
                                for gt in ground_truth
                            )
                            icon = "✅" if is_relevant else "❌"

                            st.markdown(f"{icon} `{r['pdf_name']}` (p.{r['page_num']})")
                            st.caption(f"Score: {r['score']:.4f}")

# -----------------------------------------------------------------------------
# Main Router
# -----------------------------------------------------------------------------
def main():
    if selected_page == "Search":
        render_search()
    elif selected_page == "Document Management":
        render_management()
    elif selected_page == "Evaluation":
        render_evaluation()

if __name__ == "__main__":
    main()
