import os
import json
import logging
import time
from pathlib import Path
from dotenv import load_dotenv
from Bio import Entrez
import requests
from datetime import datetime
import numpy as np
import faiss
from embed import get_embedding
from langchain.text_splitter import RecursiveCharacterTextSplitter
import re

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

# Load environment variables
load_dotenv()
NCBI_API_KEY = os.getenv("NCBI_API_KEY")
NCBI_EMAIL = os.getenv("NCBI_EMAIL")

if not NCBI_API_KEY:
    logging.warning("NCBI API key not found in .env file. Rate limits will be lower.")

# Set Entrez email and API key
Entrez.email = NCBI_EMAIL
Entrez.api_key = NCBI_API_KEY

# Base URL for NCBI E-utilities (for requests fallback)
BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"

def fetch_pmc_ids(pmids, batch_size=100):
    """
    Fetch PMC IDs for a list of PMIDs in batches.
    Args:
        pmids (list): List of PMIDs.
        batch_size (int): Number of PMIDs per batch.
    Returns:
        list: List of dictionaries with PMID and PMCID (or None).
    """
    all_results = []

    for i in range(0, len(pmids), batch_size):
        batch_pmids = pmids[i:i + batch_size]
        logging.info(f"Fetching PMC IDs for batch {i // batch_size + 1}/{len(pmids) // batch_size + 1}...")

        try:
            # First try using elink to get PMC IDs
            handle = Entrez.elink(
                dbfrom="pubmed",
                db="pmc",
                id=batch_pmids,
                retmode="json"
            )
            
            # Parse the JSON response
            response = json.load(handle)
            handle.close()

            # Process each PMID in the batch
            for pmid in batch_pmids:
                pmcid = None
                
                # Look for the corresponding link set
                for linkset in response.get("linksets", []):
                    if str(linkset.get("ids", [None])[0]) == str(pmid):
                        # Look for PMC ID in the links
                        for link in linkset.get("linksetdbs", []):
                            if link.get("links"):
                                pmcid = f"PMC{link['links'][0]}"
                                break
                
                # If no PMC ID found through elink, try esummary
                if not pmcid:
                    try:
                        handle = Entrez.esummary(db="pubmed", id=pmid, retmode="json")
                        summary = json.load(handle)
                        handle.close()
                        
                        if "result" in summary and pmid in summary["result"]:
                            article = summary["result"][pmid]
                            if "articleids" in article:
                                for aid in article["articleids"]:
                                    if aid.get("idtype") == "pmc":
                                        pmcid = f"PMC{aid['value']}"
                                        break
                    except Exception as e:
                        logging.debug(f"Error fetching PMC ID for PMID {pmid} through esummary: {e}")
                
                all_results.append({
                    "pmid": pmid,
                    "pmcid": pmcid
                })

            # Delay between batches to respect rate limits
            time.sleep(0.34)  # ~3 requests per second

        except Exception as e:
            logging.error(f"Error fetching PMC IDs for batch starting at {i}: {e}")
            # Try alternative method for this batch
            for pmid in batch_pmids:
                try:
                    # Try direct esearch to PMC
                    handle = Entrez.esearch(
                        db="pmc",
                        term=f"{pmid}[pmid]",
                        retmode="json"
                    )
                    result = json.load(handle)
                    handle.close()
                    
                    pmcid = None
                    if result.get("esearchresult", {}).get("idlist"):
                        pmcid = f"PMC{result['esearchresult']['idlist'][0]}"
                except Exception as e:
                    logging.debug(f"Error fetching PMC ID for PMID {pmid} through esearch: {e}")
                    pmcid = None
                
                all_results.append({
                    "pmid": pmid,
                    "pmcid": pmcid
                })
                
                # Small delay between individual requests
                time.sleep(0.1)

    return all_results

def fetch_article_details(pmid):
    """
    Fetch detailed document information for a given PMID (from fetch_pubmed_ids.py logic).
    """
    result = {
        "pmid": pmid,
        "title": None,
        "abstract": None,
        "authors": [],
        "journal": None,
        "pubdate": None,
        "pmcid": None,
        "full_text": None,
        "artifacts": {"supplementary": [], "tables": [], "figures": []}
    }
    try:
        # Step 1: Get PMCID
        link_handle = Entrez.elink(dbfrom="pubmed", db="pmc", id=pmid, linkname="pubmed_pmc")
        link_record = Entrez.read(link_handle)
        link_handle.close()
        if link_record and link_record[0]["LinkSetDb"]:
            result["pmcid"] = f"PMC{link_record[0]['LinkSetDb'][0]['Link'][0]['Id']}"
        # Step 2: Fetch metadata
        summary_handle = Entrez.esummary(db="pubmed", id=pmid)
        summary_record = Entrez.read(summary_handle)
        summary_handle.close()
        if summary_record and len(summary_record) > 0:
            doc = summary_record[0]
            result["title"] = doc.get("Title", "No title available")
            author_list = doc.get("AuthorList", [])
            if isinstance(author_list, list):
                result["authors"] = [author["Name"] for author in author_list if isinstance(author, dict) and "Name" in author]
            result["journal"] = doc.get("Source", "No journal available")
            result["pubdate"] = doc.get("PubDate", "No publication date")
        # Step 3: Fetch abstract
        fetch_handle = Entrez.efetch(db="pubmed", id=pmid, rettype="xml", retmode="xml")
        xml_data = fetch_handle.read()
        fetch_handle.close()
        try:
            import xml.etree.ElementTree as ET
            root = ET.fromstring(xml_data)
            abstract_texts = root.findall(".//AbstractText")
            if abstract_texts:
                result["abstract"] = " ".join([text.text for text in abstract_texts if text.text])
            else:
                result["abstract"] = "No abstract available"
        except ET.ParseError:
            result["abstract"] = "Error parsing abstract"
        # Step 4: Fetch full text and artifacts if PMCID exists
        if result["pmcid"]:
            try:
                fulltext_handle = Entrez.efetch(db="pmc", id=result["pmcid"].replace("PMC", ""), rettype="xml", retmode="xml")
                fulltext_xml = fulltext_handle.read()
                fulltext_handle.close()
                import xml.etree.ElementTree as ET
                fulltext_root = ET.fromstring(fulltext_xml)
                # Extract full text
                paragraphs = fulltext_root.findall(".//p")
                result["full_text"] = " ".join([p.text for p in paragraphs if p.text]) if paragraphs else "Full text not available"
                # Extract supplementary materials
                suppl_links = fulltext_root.findall(".//supplementary-material")
                for suppl in suppl_links:
                    href = suppl.find(".//media")
                    if href is not None and "xlink:href" in href.attrib:
                        result["artifacts"]["supplementary"].append({
                            "id": suppl.get("id", "N/A"),
                            "url": href.attrib["xlink:href"],
                            "caption": suppl.find(".//caption/p").text if suppl.find(".//caption/p") is not None else "N/A"
                        })
                # Extract tables
                tables = fulltext_root.findall(".//table-wrap")
                for table in tables:
                    caption = table.find(".//caption/p")
                    result["artifacts"]["tables"].append({
                        "id": table.get("id", "N/A"),
                        "caption": caption.text if caption is not None else "N/A",
                        "content": ET.tostring(table, encoding="unicode")
                    })
                # Extract figures
                figures = fulltext_root.findall(".//fig")
                for fig in figures:
                    graphic = fig.find(".//graphic")
                    if graphic is not None and "xlink:href" in graphic.attrib:
                        result["artifacts"]["figures"].append({
                            "id": fig.get("id", "N/A"),
                            "url": graphic.attrib["xlink:href"],
                            "caption": fig.find(".//caption/p").text if fig.find(".//caption/p") is not None else "N/A"
                        })
            except Exception as e:
                logging.error(f"Error fetching full text/artifacts: {e}")
                result["full_text"] = "Error fetching full text"
        return result
    except Exception as e:
        logging.error(f"Error fetching document details: {e}")
        return result

def chunk_text(text, max_bytes=35000, chunk_overlap=200):
    # Use langchain to chunk text to fit Gemini API payload size
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_bytes // 4,  # ~4 bytes per char, conservative
        chunk_overlap=chunk_overlap
    )
    return splitter.split_text(text)

def embed_article_with_chunks(article):
    # Combine title, abstract, full text
    content = f"Title: {article['title']}\nAbstract: {article['abstract']}\nFull text: {article['full_text'] or ''}"
    chunks = chunk_text(content)
    chunk_embeddings = []
    for chunk in chunks:
        try:
            emb = get_embedding(chunk)
            chunk_embeddings.append(emb)
        except Exception as e:
            print(f"Error embedding chunk: {e}")
    if not chunk_embeddings:
        return [0.0]*768  # fallback, adjust dim if needed
    # Average embeddings
    import numpy as np
    return np.mean(np.array(chunk_embeddings), axis=0).tolist()

def sanitize_dirname(name):
    # Remove invalid filesystem characters and trim
    return re.sub(r'[^\w\-_ ]', '', name)[:50].strip().replace(' ', '_')

def cli_main():
    print("\n==== PubMed Article Fetcher CLI ====")
    query = input("Enter your PubMed search query: ").strip()
    if not query:
        print("No query entered. Exiting.")
        return
    num_articles = 10
    print(f"\nSearching PubMed for: {query}\nFetching top {num_articles} articles...")
    from datetime import datetime
    current_date = datetime.now().strftime("%Y-%m-%d")
    date_criteria = "2024/04/18[Date - Publication] : 3000[Date - Publication]"
    full_query = f"({query}) AND {date_criteria}"
    try:
        handle = Entrez.esearch(db="pubmed", term=full_query, retmax=num_articles, sort="relevance", retmode="json")
        response = json.load(handle)
        handle.close()
        pmids = response["esearchresult"].get("idlist", [])
        if not pmids:
            print("No articles found for your query.")
            return
        print(f"Found {len(pmids)} articles. Fetching details...")
    except Exception as e:
        print(f"Error searching PubMed: {e}")
        return
    articles = []
    for idx, pmid in enumerate(pmids, 1):
        print(f"[{idx}/{len(pmids)}] Fetching details for PMID {pmid}...")
        details = fetch_article_details(pmid)
        articles.append(details)
    # === Gemini Embedding + FAISS Suggestion with chunking ===
    print("\nEmbedding articles with Gemini API and building FAISS index (with chunking)...")
    article_embeddings = []
    for idx, art in enumerate(articles):
        print(f"Embedding article {idx+1}/{len(articles)}...")
        emb = embed_article_with_chunks(art)
        article_embeddings.append(emb)
    import numpy as np
    emb_dim = len(article_embeddings[0])
    index = faiss.IndexFlatL2(emb_dim)
    emb_matrix = np.array(article_embeddings).astype('float32')
    index.add(emb_matrix)
    # Embed user query
    try:
        query_emb = get_embedding(query)
    except Exception as e:
        print(f"Error embedding user query: {e}")
        return
    query_emb = np.array(query_emb).astype('float32').reshape(1, -1)
    D, I = index.search(query_emb, min(3, len(articles)))
    print("\n==== Suggested Best Articles (by Gemini embedding similarity) ====")
    best_articles = [articles[idx] for idx in I[0]]
    for rank, art in enumerate(best_articles, 1):
        print(f"\n--- Best Article #{rank} ---")
        print(f"Title: {art['title']}")
        print(f"Authors: {', '.join(art['authors']) if art['authors'] else 'N/A'}")
        print(f"Journal: {art['journal']} | Date: {art['pubdate']}")
        print(f"PMID: {art['pmid']} | PMCID: {art['pmcid'] or 'N/A'}")
    # Prompt to save best articles under output/<user_query>/
    save = input("\nSave these top 3 articles to the output directory? (y/n): ").strip().lower()
    if save == 'y':
        from pathlib import Path
        dir_name = sanitize_dirname(query)
        output_dir = Path(__file__).parent / "output" / dir_name
        output_dir.mkdir(parents=True, exist_ok=True)
        for i, art in enumerate(best_articles, 1):
            fname = output_dir / f"best_article_{i}_pmid_{art['pmid']}.json"
            with open(fname, "w", encoding="utf-8") as f:
                json.dump(art, f, ensure_ascii=False, indent=2)
            print(f"Saved: {fname}")
    else:
        print("Articles not saved.")
    # Prompt to display full text of a selected article
    while True:
        sel = input("\nEnter 1, 2, or 3 to display the full text of a best article, or press Enter to exit: ").strip()
        if not sel:
            break
        try:
            idx = int(sel) - 1
            if 0 <= idx < len(best_articles):
                art = best_articles[idx]
                print(f"\n--- Full Text of Best Article #{sel} ---\n")
                print(art['full_text'] or 'No full text available.')
            else:
                print("Invalid selection.")
        except ValueError:
            print("Please enter a valid number.")

if __name__ == "__main__":
    cli_main()