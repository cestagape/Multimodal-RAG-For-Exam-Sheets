#http://localhost:8501

import streamlit as st
import shutil
import logging
import json
import random
import pandas as pd
import numpy as np
import altair as alt
from pathlib import Path
from urllib.parse import quote
import warnings
import time

from src import PDFRetrievalSystem
from src.evaluator import Evaluator
from src.model_registry import ModelRegistry
from src.config import Config
from src.ui_utils import get_pdf_cover, get_pdf_page_image

warnings.filterwarnings('ignore', message='.*ScriptRunContext.*')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


STATIC_PDF_DIR = Path("static") / "pdfs"


def _ensure_static_pdf(pdf_path: Path) -> bool:
    """Mirror a PDF into Streamlit static folder for browser-openable links."""
    try:
        STATIC_PDF_DIR.mkdir(parents=True, exist_ok=True)
        target = STATIC_PDF_DIR / pdf_path.name
        if (not target.exists()) or (pdf_path.stat().st_mtime > target.stat().st_mtime):
            shutil.copy2(pdf_path, target)
        return True
    except Exception as exc:
        logger.warning(f"Failed to mirror PDF into static folder: {pdf_path} ({exc})")
        return False


def _get_open_pdf_url(pdf_path: Path) -> str:
    """Build static-serving URL for a PDF.

    With Streamlit static serving enabled, files under ./static are available
    from /app/static/... in the browser.
    """
    if not _ensure_static_pdf(pdf_path):
        return ""
    safe_name = quote(pdf_path.name)
    return f"/app/static/pdfs/{safe_name}"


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
def initialize_system(model_name=None, extraction_method=None, load_existing=False, jina_chunking_mode="page"):
    """Initialize the backend retrieval system"""
    config = Config(model_name=model_name, text_extraction_method=extraction_method, jina_chunking_mode=jina_chunking_mode) if model_name else Config()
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

    if "search_request" not in st.session_state:
        st.session_state.search_request = None
    if "search_last_payload" not in st.session_state:
        st.session_state.search_last_payload = None
    if "search_last_executed_id" not in st.session_state:
        st.session_state.search_last_executed_id = None
    if "search_last_error" not in st.session_state:
        st.session_state.search_last_error = None
    if "search_active_request_id" not in st.session_state:
        st.session_state.search_active_request_id = None

    with st.form("search_form", clear_on_submit=False):
        query_col, btn_col = st.columns([6, 1])
        with query_col:
            search_query = st.text_input(
                "Search",
                placeholder="Search for concepts, definitions, or specific content...",
                label_visibility="collapsed",
                key="main_search"
            )
        with btn_col:
            st.write("")
            run_search = st.form_submit_button(
                "Search",
                type="primary",
                use_container_width=True,
            )

    st.write("")  # Spacer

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

        selected_spec = ModelRegistry.get_model_spec(selected_model)
        selected_is_jina = selected_spec.model_type == "jina"
        current_jina_mode = getattr(st.session_state.system.config, "jina_chunking_mode", "task")

        # Trigger reload if needed
        if (selected_model != current_model or
           (not is_multimodal and selected_extraction != current_extract) or
           (selected_model == current_model and selected_is_jina and current_jina_mode != "page")):
            with st.spinner(f"Switching to {selected_model}..."):
                st.session_state.search_request = None
                st.session_state.search_last_payload = None
                st.session_state.search_last_executed_id = None
                st.session_state.search_last_error = None
                st.session_state.search_active_request_id = None
                target_jina_mode = "page" if selected_is_jina else current_jina_mode
                st.session_state.system = initialize_system(
                    selected_model,
                    selected_extraction,
                    load_existing=True,
                    jina_chunking_mode=target_jina_mode,
                )
                st.rerun()

    if run_search:
        if not search_query.strip():
            st.session_state.search_last_error = "Please enter a query before searching."
            st.session_state.search_request = None
        else:
            request_id = time.time_ns()
            st.session_state.search_active_request_id = request_id
            st.session_state.search_request = {
                "request_id": request_id,
                "query": search_query.strip(),
                "top_k": int(top_k),
                "sort_by": sort_by,
                "model_name": st.session_state.system.config.model_name,
            }
            st.session_state.search_last_error = None

    with col_results:
        request = st.session_state.get("search_request")
        if request is None:
            st.info("Type a query and click Search.")
            return

        try:
            if request["request_id"] != st.session_state.get("search_last_executed_id"):
                active_request_id = request["request_id"]
                st.session_state.search_active_request_id = active_request_id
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

                if st.session_state.get("search_active_request_id") != active_request_id:
                    st.info("Search replaced by a newer request.")
                    return

                # 1. Model Loading
                if hasattr(system.embedding_gen, 'model') and system.embedding_gen.model is None:
                    with st.spinner(f"Loading {system.config.model_name} model..."):
                        system.embedding_gen.load_model()

                if st.session_state.get("search_active_request_id") != active_request_id:
                    st.info("Search replaced by a newer request.")
                    return

                # 2. Index Optimization (Text Mode Only)
                if system.mode == "text":
                    if system.retrieval._dirty or system.retrieval._global_embeddings is None:
                        with st.spinner("Optimizing search index..."):
                            system.retrieval._rebuild_index()

                if st.session_state.get("search_active_request_id") != active_request_id:
                    st.info("Search replaced by a newer request.")
                    return

                with st.spinner("Searching..."):
                    results = system.search(request["query"], top_k=request["top_k"] * 2)

                if request["sort_by"] == "Name A-Z":
                    results.sort(key=lambda x: x['pdf_name'])
                elif request["sort_by"] == "Name Z-A":
                    results.sort(key=lambda x: x['pdf_name'], reverse=True)
                elif request["sort_by"] == "Page Number":
                    results.sort(key=lambda x: (x['pdf_name'], x['page_num']))
                else:  # Relevance
                    results.sort(key=lambda x: x['score'], reverse=True)

                st.session_state.search_last_payload = {
                    "request": request,
                    "results": results,
                }
                st.session_state.search_last_executed_id = active_request_id
                st.session_state.search_last_error = None

            if st.session_state.get("search_last_error"):
                st.error(f"Search error: {st.session_state.search_last_error}")
                return

            payload = st.session_state.get("search_last_payload")
            if not payload:
                st.info("No search has been executed yet.")
                return

            executed_request = payload["request"]
            results = payload["results"]

            if search_query.strip() and search_query.strip() != executed_request["query"]:
                st.caption("Input changed since last run. Click Search to run the new query.")

            if not results:
                st.warning("No matches found.")
                return

            display_results = results[:executed_request["top_k"]]

            st.markdown(f"Found **{len(results)}** matches (Showing top {len(display_results)})")
            st.caption(
                f"Query: \"{executed_request['query']}\" | "
                f"Model: {executed_request['model_name']} | "
                f"Sort: {executed_request['sort_by']}"
            )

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
                        pdf_url = _get_open_pdf_url(pdf_path)
                        if pdf_url:
                            href = f'<a href="{pdf_url}" target="_blank" class="card-title" style="color:#FF4B4B; font-size:0.9rem;">📄 Open PDF</a>'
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
            st.session_state.search_last_error = str(e)
            st.error(f"Search error: {e}")

# -----------------------------------------------------------------------------
# Page: Document Management
# -----------------------------------------------------------------------------
def render_management():
    st.header("📂 Document Management")

    # Pre-fetch status for stats and table rendering.
    status_data = st.session_state.system.get_document_status()
    
    # System Stats
    try:
        if hasattr(st.session_state.system, 'storage'):
            # Count actual PDF files in the pdfs directory
            pdf_files = list(st.session_state.system.config.pdfs_dir.glob("*.pdf"))

            # Count pages from persisted metadata across indexed documents.
            # This avoids showing 0 before retrieval cache is loaded in memory.
            total_pages = sum((item.get("page_count") or 0) for item in status_data)
            
            col1, col2 = st.columns(2)
            col1.metric("PDFs", len(pdf_files))
            col2.metric("Pages", total_pages)
            
    except Exception as e:
        st.error(f"Error loading stats: {e}")
    
    st.markdown("---")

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
                    has_jina = any(
                        ModelRegistry.get_model_spec(m).model_type == "jina"
                        for m in multi_models
                    )
                    if has_jina:
                        jina_chunking_label = st.radio(
                            "Jina Chunking",
                            ["Task chunks", "Whole page"],
                            horizontal=True,
                            help="Task chunks: crops each detected task region. Whole page: one image per page.",
                            key="bulk_jina_chunking"
                        )
                        jina_chunking_mode = "task" if jina_chunking_label == "Task chunks" else "page"
                    else:
                        jina_chunking_mode = "task"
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
                                        mode = jina_chunking_mode if ModelRegistry.get_model_spec(model).model_type == "jina" else "task"
                                        st.session_state.system.run_multimodal_pipeline(pdf_path, model, jina_chunking_mode=mode)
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

    if "inference_timing_result" not in st.session_state:
        st.session_state.inference_timing_result = []

    # Create two columns for configuration
    col1, col2 = st.columns(2)
    
    selected_datasets = []
    
    # Left Column: Test Dataset
    with col1:
        st.subheader("Test Dataset")
        data_source = st.radio("Source", ["Repository", "Upload"], horizontal=True)
        
        if data_source == "Upload":
            uploaded_files = st.file_uploader("Upload JSON", type=['json'], accept_multiple_files=True)
            if uploaded_files:
                for uf in uploaded_files:
                    selected_datasets.append({
                        "name": uf.name,
                        "data": json.load(uf),
                    })
        else:
            td_dir = Path("data/test_data")
            if td_dir.exists():
                files = sorted([f.name for f in td_dir.glob("*.json")])
                selected_files = st.multiselect(
                    "Select Files",
                    files,
                    default=files[:1] if files else [],
                ) if files else []
                for sel in selected_files:
                    with open(td_dir / sel, encoding="utf-8") as f:
                        selected_datasets.append({
                            "name": sel,
                            "data": json.load(f),
                        })
    
    primary_dataset = selected_datasets[0]["data"] if selected_datasets else None
    primary_dataset_name = selected_datasets[0]["name"] if selected_datasets else None

    def _safe_name(value: str) -> str:
        stem = Path(value).stem if value else "unnamed"
        return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in stem)

    # Right Column: Benchmark Config
    with col2:
        st.subheader("Run Benchmark")
        target_models = st.multiselect("Models to Benchmark", ModelRegistry.list_models())

        benchmark_runs = st.number_input(
            "Number of runs",
            min_value=1,
            max_value=50,
            value=5,
            step=1,
            help="Runs the same benchmark multiple times and averages metrics.",
            key="main_benchmark_runs",
        )

        use_deterministic_seed = st.checkbox(
            "Use deterministic seed",
            value=True,
            help="Applies a fixed seed for Python/NumPy/Torch before each run.",
            key="main_benchmark_use_seed",
        )

        benchmark_seed = st.number_input(
            "Random seed",
            min_value=0,
            max_value=2_147_483_647,
            value=42,
            step=1,
            key="main_benchmark_seed",
            disabled=not use_deterministic_seed,
        )

        reindex_between_runs = st.checkbox(
            "Re-index between runs",
            value=False,
            help="If enabled, each run rebuilds indices before evaluation (slower, captures indexing variability).",
            key="main_benchmark_reindex_between_runs",
        )
        
        st.write("") # Spacer
        run_btn = st.button("Start Benchmark", type="primary", disabled=not (selected_datasets and target_models))
    
    st.markdown("---")

    if run_btn:
        def _set_benchmark_seed(seed: int) -> None:
            random.seed(seed)
            np.random.seed(seed)
            try:
                import torch
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
                if hasattr(torch.backends, "cudnn"):
                    torch.backends.cudnn.deterministic = True
                    torch.backends.cudnn.benchmark = False
            except Exception:
                pass

        with st.spinner("Benchmarking..."):
            try:
                benchmark_timestamp = time.strftime("%Y%m%d_%H%M%S")
                results_dir = Path("data/results/performance") / benchmark_timestamp
                results_dir.mkdir(parents=True, exist_ok=True)
                saved_csv_files = []
                manifest_rows = []

                total_runs = int(benchmark_runs)
                total_units = len(selected_datasets) * total_runs
                completed_units = 0
                progress_bar = st.progress(0)
                progress_text = st.empty()

                # Set seed once at the beginning of the benchmark session.
                if use_deterministic_seed:
                    _set_benchmark_seed(int(benchmark_seed))

                for dataset_idx, dataset in enumerate(selected_datasets):
                    dataset_name = dataset["name"]
                    dataset_data = dataset["data"]

                    run_summaries = []
                    first_run_details = None

                    for run_idx in range(total_runs):
                        progress_text.write(
                            f"Dataset {dataset_idx + 1}/{len(selected_datasets)} | "
                            f"Run {run_idx + 1}/{total_runs}: {dataset_name}"
                        )

                        evaluator = Evaluator(test_data=dataset_data)
                        run_df, run_details = evaluator.compare_models(
                            target_models,
                            ingest=reindex_between_runs,
                        )

                        run_df = run_df.copy().reset_index().rename(columns={"index": "model"})
                        run_df["run"] = run_idx + 1
                        run_summaries.append(run_df)

                        if first_run_details is None:
                            first_run_details = run_details

                        completed_units += 1
                        progress_bar.progress(completed_units / total_units)

                    all_runs_df = pd.concat(run_summaries, ignore_index=True)
                    metric_cols = [c for c in all_runs_df.columns if c not in ["model", "run"]]

                    avg_df = all_runs_df.groupby("model", as_index=True)[metric_cols].mean()
                    std_df = all_runs_df.groupby("model", as_index=True)[metric_cols].std().fillna(0.0)

                    safe_dataset = _safe_name(dataset_name)
                    base_name = f"{safe_dataset}"

                    avg_csv = results_dir / f"{base_name}_avg.csv"
                    std_csv = results_dir / f"{base_name}_std.csv"
                    runs_csv = results_dir / f"{base_name}_runs.csv"

                    avg_df.to_csv(avg_csv, index_label="model")
                    std_df.to_csv(std_csv, index_label="model")
                    all_runs_df.to_csv(runs_csv, index=False)

                    saved_csv_files.extend([avg_csv, std_csv, runs_csv])
                    manifest_rows.append(
                        {
                            "benchmark_timestamp": benchmark_timestamp,
                            "dataset_name": dataset_name,
                            "runs": total_runs,
                            "use_seed": use_deterministic_seed,
                            "seed": int(benchmark_seed) if use_deterministic_seed else "",
                            "reindex_between_runs": reindex_between_runs,
                            "models": "|".join(target_models),
                            "data_source": data_source,
                            "avg_csv": str(avg_csv),
                            "std_csv": str(std_csv),
                            "runs_csv": str(runs_csv),
                        }
                    )

                    results_df = avg_df
                    detailed_results = first_run_details or {}

                    st.markdown("---")
                    st.subheader(f"Results: {dataset_name}")

                    # Create columns for Table and Graph
                    res_col1, res_col2 = st.columns(2)

                    with res_col1:
                        st.subheader("Results Table")
                        st.dataframe(style_eval_results_table(results_df), use_container_width=True)
                        st.caption(
                            f"Averaged across {total_runs} run(s)"
                            + (f" with seed {int(benchmark_seed)}" if use_deterministic_seed else " without fixed seed")
                            + (" | re-indexing between runs enabled" if reindex_between_runs else " | using pre-indexed embeddings")
                        )

                        if total_runs > 1:
                            st.subheader("Std Dev Across Runs")
                            st.dataframe(style_eval_results_table(std_df), use_container_width=True)

                    with res_col2:
                        st.subheader("Performance Chart")
                        chart_data = results_df.reset_index().melt('model', var_name='Metric', value_name='Score')

                        chart = alt.Chart(chart_data).mark_bar().encode(
                            x=alt.X('model', axis=alt.Axis(title=None, labelAngle=-45)),
                            y=alt.Y('Score', scale=alt.Scale(domain=[0, 1])),
                            color='Metric',
                            xOffset='Metric',
                            tooltip=['model', 'Metric', 'Score']
                        )
                        st.altair_chart(chart, use_container_width=True)

                    # Detailed Analysis
                    st.markdown("---")
                    st.subheader("📝 Detailed Case Analysis")
                    st.caption(f"Dataset: {dataset_name}")

                    if target_models:
                        first_model_name = target_models[0]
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

                                cols = st.columns(len(target_models))

                                for idx, model_name in enumerate(target_models):
                                    model_res = detailed_results[model_name][i]
                                    retrieved = model_res['retrieved']
                                    metrics = model_res['metrics']

                                    with cols[idx]:
                                        st.markdown(f"**{model_name}**")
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

                if saved_csv_files:
                    st.success(f"Saved benchmark CSV files to {results_dir}")
                    for p in saved_csv_files:
                        st.caption(str(p))

                if manifest_rows:
                    manifest_df = pd.DataFrame(manifest_rows)
                    manifest_csv = results_dir / "benchmark_manifest.csv"
                    manifest_df.to_csv(manifest_csv, index=False)
                    st.caption(f"Manifest: {manifest_csv}")
                
            except Exception as e:
                st.error(f"Benchmark failed: {e}")
                logger.error(f"Benchmark error: {e}", exc_info=True)

    idx_time_tab, dpi_tab, inf_time_tab = st.tabs([
        "⏱️ Indexing Time by Pipeline",
        "🔬 Multimodal DPI Sensitivity",
        "⚡ Inference Time by Pipeline",
    ])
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
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            out_dir = Path("data/results/indexing_time") / timestamp
            out_dir.mkdir(parents=True, exist_ok=True)

            detailed_df = pd.DataFrame(results)
            detailed_csv = out_dir / "indexing_time_detailed.csv"
            detailed_df.to_csv(detailed_csv, index=False)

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
            summary_csv = out_dir / "indexing_time_summary.csv"
            summary_df.to_csv(summary_csv, index=False)

            manifest_df = pd.DataFrame([
                {
                    "timestamp": timestamp,
                    "pipelines": "|".join(selected_pipeline_types),
                    "pdfs": "|".join(selected_pdfs),
                    "dpi": selected_dpi,
                    "text_methods": "|".join(selected_text_methods),
                    "text_models": "|".join(selected_text_models),
                    "multimodal_models": "|".join(selected_multimodal_models),
                    "vlm_models": "|".join(selected_vlm_models),
                    "detailed_csv": str(detailed_csv),
                    "summary_csv": str(summary_csv),
                }
            ])
            manifest_csv = out_dir / "indexing_time_manifest.csv"
            manifest_df.to_csv(manifest_csv, index=False)

            st.caption(f"Saved indexing time results to {out_dir}")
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

    with dpi_tab:
        st.caption("Analyze how image resolution (DPI) affects retrieval performance for multimodal models. Note: This creates separate indices for each DPI setting.")

        col_dpi1, col_dpi2 = st.columns(2)

        with col_dpi1:
            multimodal_models = ModelRegistry.get_multimodal_models()
            target_models_dpi = st.multiselect(
                "Select Multimodal Models",
                multimodal_models,
                default=multimodal_models[:1] if multimodal_models else [],
                key="dpi_model_select",
            )

            dpi_options = [72, 100, 150, 200, 300]
            selected_dpis = st.multiselect("Select DPIs to Test", dpi_options, default=[72, 150], key="dpi_select")

        with col_dpi2:
            st.write("")
            st.write("")
            dpi_runs = st.number_input(
                "DPI runs",
                min_value=1,
                max_value=50,
                value=5,
                step=1,
                help="Runs each selected model/DPI evaluation multiple times and averages metrics.",
                key="dpi_analysis_runs",
            )
            run_dpi_btn = st.button("Run DPI Analysis", type="primary", disabled=not (primary_dataset and target_models_dpi and selected_dpis), key="btn_run_dpi")

        if run_dpi_btn:
            evaluator = Evaluator(test_data=primary_dataset)
            with st.spinner("Running DPI Analysis... This may take a while to process images."):
                try:
                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                    out_dir = Path("data/results/dpi_sensitivity") / timestamp
                    out_dir.mkdir(parents=True, exist_ok=True)

                    model_entries = []
                    manifest_rows = []
                    total_runs_dpi = int(dpi_runs)
                    total_units_dpi = max(1, len(target_models_dpi) * total_runs_dpi)
                    completed_units_dpi = 0
                    progress_bar_dpi = st.progress(0)
                    progress_text_dpi = st.empty()

                    for model_idx, model_name in enumerate(target_models_dpi):
                        run_summaries = []
                        first_run_details = None
                        detail_rows = []

                        for run_idx in range(total_runs_dpi):
                            progress_text_dpi.write(
                                f"Model {model_idx + 1}/{len(target_models_dpi)} | "
                                f"Run {run_idx + 1}/{total_runs_dpi}: {model_name}"
                            )
                            run_df, run_details = evaluator.evaluate_dpi_variants(model_name, selected_dpis)

                            if run_df is not None and not run_df.empty:
                                run_df_with_run = run_df.reset_index().copy()
                                run_df_with_run["run"] = run_idx + 1
                                run_summaries.append(run_df_with_run)

                            if first_run_details is None:
                                first_run_details = run_details

                            for dpi, cases in run_details.items():
                                for case_idx, case in enumerate(cases, start=1):
                                    m = case.get("metrics", {})
                                    detail_rows.append(
                                        {
                                            "model": model_name,
                                            "run": run_idx + 1,
                                            "dpi": dpi,
                                            "case": case_idx,
                                            "query": case.get("query", ""),
                                            "recall": m.get("recall"),
                                            "mrr": m.get("mrr"),
                                        }
                                    )

                            completed_units_dpi += 1
                            progress_bar_dpi.progress(min(1.0, completed_units_dpi / total_units_dpi))

                        if run_summaries:
                            all_runs_df = pd.concat(run_summaries, ignore_index=True)
                            metric_cols = [c for c in all_runs_df.columns if c not in ["DPI", "run"]]
                            avg_df = all_runs_df.groupby("DPI", as_index=True)[metric_cols].mean().sort_index()
                            std_df = all_runs_df.groupby("DPI", as_index=True)[metric_cols].std().fillna(0.0).sort_index()
                        else:
                            all_runs_df = pd.DataFrame(columns=["DPI", "Recall@5", "MRR@5", "run"])
                            avg_df = pd.DataFrame(columns=["Recall@5", "MRR@5"])
                            std_df = pd.DataFrame(columns=["Recall@5", "MRR@5"])

                        detailed_results = first_run_details or {}

                        safe_model = _safe_name(model_name)
                        summary_avg_csv = out_dir / f"{safe_model}_dpi_summary_avg.csv"
                        summary_std_csv = out_dir / f"{safe_model}_dpi_summary_std.csv"
                        summary_runs_csv = out_dir / f"{safe_model}_dpi_summary_runs.csv"
                        details_csv = out_dir / f"{safe_model}_dpi_details.csv"

                        if avg_df is not None and not avg_df.empty:
                            avg_df.to_csv(summary_avg_csv, index=True)
                        else:
                            pd.DataFrame().to_csv(summary_avg_csv, index=False)

                        if std_df is not None and not std_df.empty:
                            std_df.to_csv(summary_std_csv, index=True)
                        else:
                            pd.DataFrame().to_csv(summary_std_csv, index=False)

                        if all_runs_df is not None and not all_runs_df.empty:
                            all_runs_df.to_csv(summary_runs_csv, index=False)
                        else:
                            pd.DataFrame().to_csv(summary_runs_csv, index=False)

                        pd.DataFrame(detail_rows).to_csv(details_csv, index=False)

                        model_entries.append(
                            {
                                "model": model_name,
                                "runs": int(dpi_runs),
                                "selected_dpis": list(selected_dpis),
                                "results_df": avg_df,
                                "std_df": std_df,
                                "detailed_results": detailed_results,
                                "summary_avg_csv": str(summary_avg_csv),
                                "summary_std_csv": str(summary_std_csv),
                                "summary_runs_csv": str(summary_runs_csv),
                                "details_csv": str(details_csv),
                            }
                        )

                        manifest_rows.append(
                            {
                                "timestamp": timestamp,
                                "dataset_name": primary_dataset_name,
                                "model": model_name,
                                "runs": int(dpi_runs),
                                "selected_dpis": "|".join(map(str, selected_dpis)),
                                "summary_avg_csv": str(summary_avg_csv),
                                "summary_std_csv": str(summary_std_csv),
                                "summary_runs_csv": str(summary_runs_csv),
                                "details_csv": str(details_csv),
                            }
                        )

                    manifest_csv = out_dir / "dpi_manifest.csv"
                    pd.DataFrame(manifest_rows).to_csv(manifest_csv, index=False)
                    progress_text_dpi.write(
                        f"Completed {completed_units_dpi}/{total_units_dpi} model-run unit(s)."
                    )
                    progress_bar_dpi.progress(1.0)
                    st.session_state.dpi_analysis_result = {
                        "dataset_name": primary_dataset_name,
                        "models": model_entries,
                        "output_dir": str(out_dir),
                        "manifest_csv": str(manifest_csv),
                    }
                except Exception as e:
                    st.error(f"DPI Analysis failed: {e}")
                    logger.error(f"DPI Analysis error: {e}", exc_info=True)

        dpi_result = st.session_state.get("dpi_analysis_result")
        if dpi_result:
            dataset_name_for_result = dpi_result.get("dataset_name")
            model_entries = dpi_result.get("models", [])
            output_dir = dpi_result.get("output_dir")
            manifest_csv = dpi_result.get("manifest_csv")

            if not model_entries:
                st.warning("No DPI results available. Ensure PDFs exist in data/pdfs and run the analysis again.")
            else:
                st.success("Analysis Complete!")
                if dataset_name_for_result:
                    st.caption(f"Dataset: {dataset_name_for_result}")
                if output_dir:
                    st.caption(f"Saved to {output_dir}")
                if manifest_csv:
                    st.caption(f"Manifest: {manifest_csv}")

                for model_entry in model_entries:
                    model_name = model_entry["model"]
                    total_runs = model_entry.get("runs", 1)
                    selected_dpis = model_entry["selected_dpis"]
                    results_df = model_entry["results_df"]
                    std_df = model_entry.get("std_df")
                    detailed_results = model_entry["detailed_results"]

                    st.markdown("---")
                    st.subheader(f"Model: {model_name}")
                    st.caption(f"Summary AVG CSV: {model_entry['summary_avg_csv']}")
                    st.caption(f"Summary STD CSV: {model_entry['summary_std_csv']}")
                    st.caption(f"Summary RUNS CSV: {model_entry['summary_runs_csv']}")
                    st.caption(f"Details CSV: {model_entry['details_csv']}")
                    st.caption(f"Averaged across {total_runs} run(s)")

                    if results_df is None or results_df.empty:
                        st.info("No summary results for this model.")
                        continue

                    res_col1, res_col2 = st.columns(2)

                    with res_col1:
                        st.subheader("Results Table")
                        st.dataframe(style_eval_results_table(results_df), use_container_width=True)
                        if total_runs > 1 and std_df is not None and not std_df.empty:
                            st.subheader("Std Dev Across Runs")
                            st.dataframe(style_eval_results_table(std_df), use_container_width=True)

                    with res_col2:
                        st.subheader("Performance Chart")
                        chart_data = results_df.reset_index().melt('DPI', var_name='Metric', value_name='Score')

                        chart = alt.Chart(chart_data).mark_line(point=True).encode(
                            x=alt.X('DPI', axis=alt.Axis(title='Image Resolution (DPI)')),
                            y=alt.Y('Score', scale=alt.Scale(domain=[0, 1.0])),
                            color='Metric',
                            tooltip=['DPI', 'Metric', 'Score']
                        ).properties(
                            title=f"Performance vs DPI: {model_name}"
                        )
                        st.altair_chart(chart, use_container_width=True)

                    st.markdown("---")
                    st.subheader("📝 Detailed Case Analysis")

                    available_dpis = [dpi for dpi in selected_dpis if dpi in detailed_results and detailed_results[dpi]]
                    if not available_dpis:
                        st.info("No per-case details available for the selected DPIs.")
                        continue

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

    with inf_time_tab:
        st.caption("Benchmark query-time inference latency across pipelines using existing indices (no re-indexing).")

        text_models_inf = ModelRegistry.get_text_models()
        multimodal_models_inf = ModelRegistry.get_multimodal_models()
        vlm_models_inf = ModelRegistry.get_vlm_models()

        inf_col_1, inf_col_2, inf_col_3 = st.columns(3)

        with inf_col_1:
            selected_inf_pipelines = st.multiselect(
                "Pipelines",
                ["Text", "Multimodal", "VLM"],
                default=["Text", "Multimodal", "VLM"],
                key="inf_time_pipelines",
            )
            top_k_inf = st.slider("Top-K", 1, 20, 5, key="inf_time_topk")

        with inf_col_2:
            selected_inf_text_models = st.multiselect(
                "Text models",
                text_models_inf,
                default=text_models_inf[:1] if text_models_inf else [],
                key="inf_time_text_models",
            )
            selected_inf_multimodal_models = st.multiselect(
                "Multimodal models",
                multimodal_models_inf,
                default=multimodal_models_inf[:1] if multimodal_models_inf else [],
                key="inf_time_multimodal_models",
            )

        with inf_col_3:
            selected_inf_vlm_models = st.multiselect(
                "VLM models",
                vlm_models_inf,
                default=vlm_models_inf[:1] if vlm_models_inf else [],
                key="inf_time_vlm_models",
            )
            repeats_inf = st.number_input("Repeats per query", min_value=1, max_value=10, value=3, step=1, key="inf_time_repeats")

        query_options = []
        if primary_dataset:
            query_options = [case.get("query", "") for case in primary_dataset if case.get("query")]

        use_dataset_queries = st.checkbox(
            "Use currently selected dataset queries",
            value=bool(query_options),
            key="inf_time_use_dataset_queries",
            disabled=not query_options,
        )

        manual_queries_text = st.text_area(
            "Manual queries (one per line)",
            value="",
            key="inf_time_manual_queries",
            disabled=use_dataset_queries,
            placeholder="Enter one query per line if you don't use dataset queries.",
        )

        if use_dataset_queries:
            max_default = min(len(query_options), 20) if query_options else 0
            selected_query_count = st.slider(
                "Number of dataset queries",
                1,
                len(query_options),
                max_default if max_default else 1,
                key="inf_time_query_count",
            ) if query_options else 0
            inference_queries = query_options[:selected_query_count] if query_options else []
        else:
            inference_queries = [q.strip() for q in manual_queries_text.splitlines() if q.strip()]

        inf_jobs = []
        if "Text" in selected_inf_pipelines:
            for model_name in selected_inf_text_models:
                inf_jobs.append({"pipeline": "text", "model_name": model_name})

        if "Multimodal" in selected_inf_pipelines:
            for model_name in selected_inf_multimodal_models:
                inf_jobs.append({"pipeline": "multimodal", "model_name": model_name})

        if "VLM" in selected_inf_pipelines:
            for model_name in selected_inf_vlm_models:
                inf_jobs.append({"pipeline": "vlm", "model_name": model_name})

        run_inference_timing = st.button(
            "Run inference timing",
            key="inf_time_run_btn",
            type="primary",
            disabled=not inference_queries or not inf_jobs,
        )

        if run_inference_timing:
            inf_results = []
            total_runs = len(inference_queries) * len(inf_jobs) * int(repeats_inf)
            completed_runs = 0
            progress_bar = st.progress(0)
            progress_text = st.empty()

            for job in inf_jobs:
                model_name = job["model_name"]
                pipeline_name = job["pipeline"]
                status = "success"
                error = ""

                try:
                    config = Config(model_name=model_name)
                    system = PDFRetrievalSystem(config)
                    system.load_all_pdfs()

                    if hasattr(system.embedding_gen, "model") and system.embedding_gen.model is None:
                        system.embedding_gen.load_model()

                    if system.mode == "text" and (system.retrieval._dirty or system.retrieval._global_embeddings is None):
                        system.retrieval._rebuild_index()

                    # Warm-up run (not measured) to reduce startup noise.
                    warmup_query = inference_queries[0]
                    system.search(warmup_query, top_k=top_k_inf)

                    for query in inference_queries:
                        for repeat_idx in range(int(repeats_inf)):
                            completed_runs += 1
                            progress_text.write(
                                f"Running {completed_runs}/{total_runs}: {pipeline_name} | {model_name} | repeat {repeat_idx + 1}"
                            )

                            start_time = time.perf_counter()
                            system.search(query, top_k=top_k_inf)
                            elapsed_seconds = round(time.perf_counter() - start_time, 6)

                            inf_results.append(
                                {
                                    "pipeline": pipeline_name,
                                    "model_name": model_name,
                                    "query": query,
                                    "repeat": repeat_idx + 1,
                                    "top_k": top_k_inf,
                                    "status": status,
                                    "error": error,
                                    "elapsed_seconds": elapsed_seconds,
                                }
                            )
                            progress_bar.progress(completed_runs / total_runs)

                except Exception as exc:
                    status = "failed"
                    error = str(exc)
                    for query in inference_queries:
                        for repeat_idx in range(int(repeats_inf)):
                            completed_runs += 1
                            inf_results.append(
                                {
                                    "pipeline": pipeline_name,
                                    "model_name": model_name,
                                    "query": query,
                                    "repeat": repeat_idx + 1,
                                    "top_k": top_k_inf,
                                    "status": status,
                                    "error": error,
                                    "elapsed_seconds": None,
                                }
                            )
                            progress_bar.progress(completed_runs / total_runs)

            st.session_state["inference_timing_result"] = inf_results
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            out_dir = Path("data/results/inference_time") / timestamp
            out_dir.mkdir(parents=True, exist_ok=True)

            inf_df_save = pd.DataFrame(inf_results)
            detailed_csv = out_dir / "inference_time_detailed.csv"
            inf_df_save.to_csv(detailed_csv, index=False)

            success_df_save = inf_df_save[inf_df_save["status"] == "success"].copy()
            if not success_df_save.empty:
                summary_df_save = (
                    success_df_save
                    .groupby(["pipeline", "model_name"], as_index=False)
                    .agg(
                        runs=("elapsed_seconds", "count"),
                        avg_seconds=("elapsed_seconds", "mean"),
                        min_seconds=("elapsed_seconds", "min"),
                        max_seconds=("elapsed_seconds", "max"),
                    )
                )
            else:
                summary_df_save = pd.DataFrame(columns=["pipeline", "model_name", "runs", "avg_seconds", "min_seconds", "max_seconds"])

            summary_csv = out_dir / "inference_time_summary.csv"
            summary_df_save.to_csv(summary_csv, index=False)

            manifest_df = pd.DataFrame([
                {
                    "timestamp": timestamp,
                    "dataset_name": primary_dataset_name or "",
                    "pipelines": "|".join(selected_inf_pipelines),
                    "text_models": "|".join(selected_inf_text_models),
                    "multimodal_models": "|".join(selected_inf_multimodal_models),
                    "vlm_models": "|".join(selected_inf_vlm_models),
                    "top_k": top_k_inf,
                    "repeats_per_query": int(repeats_inf),
                    "query_count": len(inference_queries),
                    "detailed_csv": str(detailed_csv),
                    "summary_csv": str(summary_csv),
                }
            ])
            manifest_csv = out_dir / "inference_time_manifest.csv"
            manifest_df.to_csv(manifest_csv, index=False)

            st.caption(f"Saved inference time results to {out_dir}")
            progress_text.write(f"Completed {completed_runs}/{total_runs} runs.")

        inference_result = st.session_state.get("inference_timing_result", [])
        if inference_result:
            inf_df = pd.DataFrame(inference_result)
            st.subheader("Detailed results")
            st.dataframe(inf_df, use_container_width=True)

            success_df = inf_df[inf_df["status"] == "success"].copy()
            if not success_df.empty:
                summary_df = (
                    success_df
                    .groupby(["pipeline", "model_name"], as_index=False)
                    .agg(
                        runs=("elapsed_seconds", "count"),
                        avg_seconds=("elapsed_seconds", "mean"),
                        min_seconds=("elapsed_seconds", "min"),
                        max_seconds=("elapsed_seconds", "max"),
                    )
                )
                summary_df["avg_seconds"] = summary_df["avg_seconds"].round(6)
                summary_df["min_seconds"] = summary_df["min_seconds"].round(6)
                summary_df["max_seconds"] = summary_df["max_seconds"].round(6)

                st.subheader("Summary")
                st.dataframe(summary_df, use_container_width=True)

                chart_df = summary_df.sort_values("avg_seconds", ascending=False).copy()
                chart_df["label"] = chart_df.apply(
                    lambda row: f"{row['pipeline']} | {row['model_name']}",
                    axis=1,
                )

                inf_chart = (
                    alt.Chart(chart_df)
                    .mark_bar()
                    .encode(
                        x=alt.X("label:N", sort="-y", title="Pipeline | Model"),
                        y=alt.Y("avg_seconds:Q", title="Average inference seconds"),
                        color=alt.Color("pipeline:N", title="Pipeline"),
                        tooltip=[
                            "pipeline",
                            "model_name",
                            "runs",
                            alt.Tooltip("avg_seconds:Q", format=".6f"),
                            alt.Tooltip("min_seconds:Q", format=".6f"),
                            alt.Tooltip("max_seconds:Q", format=".6f"),
                        ],
                    )
                    .properties(height=360)
                )
                st.altair_chart(inf_chart, use_container_width=True)
            else:
                st.warning("No successful inference runs to summarize. Check errors in detailed results.")
        else:
            st.info("Run inference timing to see detailed and summary results.")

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
