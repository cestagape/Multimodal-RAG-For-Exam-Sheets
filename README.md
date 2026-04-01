# Vision & Language Project - PDF Retrieval System

This repository contains our university project for semantic search in old exam and exercise PDFs.

The app lets you:
- upload PDF documents,
- build indices with different retrieval pipelines,
- search pages semantically,
- and run reproducible evaluations (accuracy, indexing time, inference time, DPI sensitivity).

Our focus is comparing text-based retrieval against multimodal retrieval on realistic academic documents.

## 1. Quick Start

### 1.1 Requirements
- Python 3.10+ (we used Conda)
- Enough disk space for model caches and embeddings
- Optional GPU for faster indexing/inference

### 1.2 Setup

```bash
cd vl_test/PDF-search-with-VL-models

# create env (example)
conda create -n vl-project python=3.10 -y
conda activate vl-project

# install dependencies
pip install -r requirements.txt
```

### 1.3 Run the app

```bash
streamlit run app.py
```

Then open the local Streamlit URL shown in the terminal (usually http://localhost:8501).

## 2. How to Use the App (Tab by Tab)

The sidebar has three main pages:
- Search
- Document Management
- Evaluation

### 2.1 Search

Use this page after your PDFs are indexed.

What to do:
1. Enter a natural-language query in the top search bar.
2. Set filters on the left:
	 - Sort order
	 - Max results (top-k)
	 - Preview DPI
	 - Embedding model
	 - Text extraction method (for text pipelines)
3. Review ranked results with score, snippet (if available), and page thumbnail.
4. Open matched PDF pages directly from the result card.

Tip:
- Switching model/extraction can trigger loading a different precomputed index.

### 2.2 Document Management

This is where you upload files and create indices.

Upload section:
1. Add one or multiple PDFs.
2. Click Add to Library.

Processing section:
- Text tab:
	- Choose extraction method (pymupdf, tesseract, rapidocr, docling).
	- Choose one or more text embedding models.
	- Click Run Text.

- Multimodal tab:
	- Choose multimodal models (ColPali, Jina).
	- If Jina is selected, choose chunking mode (Task chunks or Whole page).
	- Click Run Multimodal.

- VLM tab:
	- Intended for VLM extraction pipelines (Qwen/Nougat).
	- Consider this path experimental in the current project version.

Document list section:
- Shows indexed status per document and per model.
- Lets you remove individual PDFs.
- Includes Clear All to wipe documents, indices, and cache.

### 2.3 Evaluation

This page has a main benchmark and three extra analyses.

Main benchmark flow:
1. Select test dataset(s) from repository JSON files or upload custom JSON.
2. Select models to benchmark.
3. Set number of runs, seed options, and re-index toggle.
4. Click Start Benchmark.
5. Inspect averaged results, standard deviations, and per-case details.

Results are saved to:
- data/results/performance/<timestamp>/

Extra evaluation tabs:
- Indexing Time by Pipeline
	- Measures end-to-end indexing duration per PDF/pipeline/model combination.

- Multimodal DPI Sensitivity
	- Tests ColPali/Jina at multiple DPI values.
	- Supports multiple runs and saves avg/std/runs outputs.

- Inference Time by Pipeline
	- Measures query-time latency over selected queries and repeats.

Outputs are saved under:
- data/results/indexing_time/<timestamp>/
- data/results/dpi_sensitivity/<timestamp>/
- data/results/inference_time/<timestamp>/

## 3. How the System Works in the Background

Our framework follows the classic two-phase retrieval design:

### 3.1 Offline indexing
Each PDF is processed into retrieval units and stored as embeddings + metadata.

Depending on pipeline, extraction is different:
- Text path:
	- Direct PDF text extraction (PyMuPDF) or OCR-like extraction.
- VLM text path:
	- Render page images, extract text via Qwen or Nougat, then embed text.
- Multimodal path:
	- Embed page/task images directly (ColPali or Jina).

Embeddings and metadata are stored in model-specific folders:
- data/embeddings/<model_folder>/
- data/metadata/<model_folder>/

### 3.2 Online querying
At search time:
1. The query is embedded with the selected model pipeline.
2. Scores are computed against indexed vectors.
3. Top-k pages are returned with metadata.

Scoring details:
- Cosine similarity is used for text, VLM-text, and Jina single-vector retrieval.
- Late interaction is used for ColPali.

### 3.3 Caching and reproducibility
- Extracted text is cached under data/cache/text_extraction to avoid repeated expensive extraction.
- Evaluation runs can use deterministic seeds and multiple runs.
- Every benchmark saves CSV outputs plus manifest files for reproducibility.

## 4. Project Scope and Evaluation Context

This system was built for a course project on searching in old exams.

From our paper setup:
- 8 real course documents
- 81 queries split into easy, medium, hard
- metrics: Recall@5 and MRR

The goal is not only best accuracy, but also understanding practical trade-offs:
- quality vs speed,
- text extraction bottlenecks,
- and behavior under visually difficult queries.

## 5. Notes and Limitations

- First-time model loading can take a while because checkpoints must be downloaded.
- Some extraction backends are less mature than others; PyMuPDF and core model paths are the most stable.
- GPU helps a lot for multimodal and VLM-heavy runs.

## 6. Suggested First Demo Workflow

If you are new to the project, use this order:
1. Run the app.
2. Upload 1-2 PDFs in Document Management.
3. Build one text index (all-MiniLM) and one multimodal index (ColPali or Jina).
4. Go to Search and compare results on the same query.
5. Run a small benchmark in Evaluation with one dataset and 1-3 models.

That gives a full end-to-end picture in under 15 minutes.

