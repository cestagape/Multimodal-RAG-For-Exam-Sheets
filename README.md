# PDF-search-with-VL-models

The project is divided into two parts. The first part is embedding based retrival and finding similar pages through embeddings the second is through multimodal embeddings


# PDF Embedding-Based Retrieval System

A complete semantic search system for PDFs using embedding-based retrieval with in-memory indexing.

### 1. set up

```bash
# Clone the project repo

# Create virtual environment
conda create -n pdfSearch python=3.10
conda activate pdfSearch

# Install dependencies
pip install -r requirements.txt

# Create data directories
mkdir -p data/{pdfs,embeddings,metadata}

# run project
streamlit run app.py



### Alternative Models

You can change the embedding model in `Config`:

```python
# For better quality (but slower)
model_name = "all-mpnet-base-v2"

# For multilingual support
model_name = "paraphrase-multilingual-MiniLM-L12-v2"

# For longer documents
model_name = "all-MiniLM-L12-v2"
