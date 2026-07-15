import os
import requests
import xml.etree.ElementTree as ET
import arxiv
from config import DATA_DIR

def clean_filename(title: str) -> str:
    """Creates a clean, safe filename from a paper title."""
    safe_title = "".join([c for c in title if c.isalnum() or c == ' ']).rstrip()
    return f"{safe_title[:50].replace(' ', '_')}"

def fetch_pubmed_papers(topic: str, start_year: int, end_year: int, limit: int) -> list:
    """Searches PubMed for biomedical research papers and saves their real abstracts."""
    downloaded = []
    query = topic.replace(" ", "+")

    # 1. Search PubMed (not PMC) — richer abstract coverage via efetch
    search_url = (
        f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
        f"?db=pubmed&term={query}&retmode=json&retmax={limit*3}"
    )
    try:
        r = requests.get(search_url, timeout=10)
        id_list = r.json().get("esearchresult", {}).get("idlist", [])
    except Exception:
        id_list = []

    if not id_list:
        return downloaded

    # 2. Fetch full records (title, abstract, pub date) as XML — much richer than esummary
    ids_str = ",".join(id_list)
    fetch_url = (
        f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
        f"?db=pubmed&id={ids_str}&retmode=xml"
    )
    try:
        fetch_r = requests.get(fetch_url, timeout=15)
        root = ET.fromstring(fetch_r.content)
    except Exception:
        return downloaded

    for article in root.findall(".//PubmedArticle"):
        try:
            title_el = article.find(".//ArticleTitle")
            title = "".join(title_el.itertext()).strip() if title_el is not None else "PubMed_Paper"

            abstract_parts = article.findall(".//Abstract/AbstractText")
            abstract = "\n".join(
                "".join(a.itertext()).strip() for a in abstract_parts
            ) if abstract_parts else ""

            pmid_el = article.find(".//PMID")
            pmid = pmid_el.text if pmid_el is not None else "unknown"

            year_el = article.find(".//PubDate/Year")
            if year_el is not None and year_el.text:
                year = int(year_el.text)
            else:
                medline_date = article.find(".//PubDate/MedlineDate")
                if medline_date is not None and medline_date.text and medline_date.text[:4].isdigit():
                    year = int(medline_date.text[:4])
                else:
                    year = start_year  # fallback if unparseable
        except Exception:
            continue

        if not (start_year <= year <= end_year):
            continue

        # Skip papers with no real abstract instead of writing placeholder text —
        # fake filler content leads to the LLM hallucinating details later.
        if not abstract.strip():
            continue

        base_name = clean_filename(title)
        txt_path = os.path.join(DATA_DIR, f"{base_name}.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(f"Title: {title}\n")
            f.write(f"Source: PubMed (PMID: {pmid})\n")
            f.write(f"Year: {year}\n\n")
            f.write("Abstract:\n")
            f.write(abstract)

        downloaded.append(txt_path)
        if len(downloaded) >= limit:
            break

    return downloaded

def fetch_arxiv_papers(topic: str, start_year: int, end_year: int, limit: int) -> list:
    """Searches arXiv for computing/physics angles on the topic."""
    downloaded = []
    client = arxiv.Client()
    search = arxiv.Search(query=topic, max_results=limit*2, sort_by=arxiv.SortCriterion.Relevance)

    try:
        for paper in client.results(search):
            year = paper.published.year
            if start_year <= year <= end_year:
                base_name = clean_filename(paper.title)
                filepath = os.path.join(DATA_DIR, f"{base_name}.pdf")

                try:
                    paper.download_pdf(dirpath=DATA_DIR, filename=f"{base_name}.pdf")
                    downloaded.append(filepath)
                except Exception:
                    # Fallback to abstract text if PDF fails or blocks
                    txt_path = os.path.join(DATA_DIR, f"{base_name}.txt")
                    with open(txt_path, "w", encoding="utf-8") as f:
                        f.write(f"Title: {paper.title}\nSource: arXiv\nYear: {year}\n\nAbstract:\n{paper.summary}")
                    downloaded.append(txt_path)

            if len(downloaded) >= limit:
                break
    except Exception:
        pass
    return downloaded

def fetch_and_download_papers(topic: str, start_year: int, end_year: int, limit: int = 5):
    """Unified engine compiling items across open-access databases."""
    pubmed_limit = limit // 2 + (limit % 2)
    arxiv_limit = limit // 2

    results = []
    results.extend(fetch_pubmed_papers(topic, start_year, end_year, pubmed_limit))
    results.extend(fetch_arxiv_papers(topic, start_year, end_year, arxiv_limit))

    return results