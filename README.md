# PubMed Article Fetcher

A Python CLI tool to fetch, rank, and analyze PubMed articles using the NCBI Entrez API, local HuggingFace embeddings, and vector search.

## Features

-   Fetches top PubMed articles for any user query (no date restriction, retrieves best results till date)
-   Retrieves detailed article information including:
    -   Title, abstract, authors, journal, publication date
    -   PMCID (if available)
    -   Full text content (when available)
    -   Supplementary materials, tables, and figures
-   Uses a local HuggingFace model (`sentence-transformers/all-MiniLM-L6-v2`) to embed article content (with automatic chunking for large payloads)
-   Ranks articles using FAISS vector search for best match to the user's query
-   Interactive CLI: displays and lets you save the best articles, and view full text
-   Saves results under `output/<your_query>/` for easy organization
-   Handles PubMed API rate limits and large article content

## Setup

1.  **Clone the repository:**

    ```bash
    git clone <repository-url>
    cd <repository-name>
    ```

2.  **Install dependencies:**

    ```bash
    pip install -r requirements.txt
    pip install sentence-transformers faiss-cpu biopython
    ```

3.  **Create a `.env` file with your NCBI credentials:**

    ```ini
    NCBI_API_KEY=your_ncbi_api_key_here
    NCBI_EMAIL=your_email_here
    ```

    -   You can obtain an NCBI API key from [NCBI](https://www.ncbi.nlm.nih.gov/account/settings/).

## Usage

Run the main script:

```bash
python main.py
```

-   Enter your PubMed search query when prompted.
-   The tool will fetch, rank, and display the best-matching articles for your query (top 10 by default).
-   You can view the full text of the top 3 articles and save them to the output directory under a folder named after your query.
-   The CLI will prompt you to select which article's full text to display.

### Example Output Directory Structure

```
output/
└── <your_query>/
    ├── best_article_1_pmid_<pmid>.json
    ├── best_article_2_pmid_<pmid>.json
    └── best_article_3_pmid_<pmid>.json
```

## Environment Variables

-   `.env` file is required in the project root with the following variables:
    -   `NCBI_API_KEY` (required for higher PubMed API rate limits)
    -   `NCBI_EMAIL` (required by NCBI)

## Troubleshooting

-   **API Key Issues:** Ensure your `.env` file is present and contains valid NCBI keys.
-   **Rate Limits:** Without an NCBI API key, you may hit rate limits and experience slowdowns or errors.
-   **Embedding Issues:** The script uses a local HuggingFace model for embeddings. Ensure `sentence-transformers` is installed. No external embedding API or key is required.
-   **Output Directory:** All results are saved under `output/` and grouped by your query for easy access.
-   **Dependencies:** If you encounter import errors, ensure all packages in `requirements.txt` and the additional dependencies above are installed.

## Contribution

Pull requests and issues are welcome! Please open an issue for bugs or feature requests.
