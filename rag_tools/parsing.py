import json
import os
import time

from rag_tools.document_prep import Document_prep
from rag_tools.load_llm import client, Model

PROMPT = (
    "Transcribe this document to Markdown. Keep headings. "
    "Start each page with a line '## Page N'. Do not summarise."
)


def parse_document(path, pages_per_part=10):
    """Split the PDF, send each part to Gemini, return one result per part."""
    parts = Document_prep(path).split_pdf(pages_per_part)
    results = []
    for first_page, part_path in parts:
        print(f"Parsing {part_path} ...")
        uploaded = client.files.upload(file=part_path)
        response = client.models.generate_content(
            model=Model,
            contents=[uploaded, PROMPT],
        )
        results.append({
            "file_name": os.path.basename(path),
            "first_page": first_page,
            "content": response.text,
        })
        time.sleep(5)  # stay under the rate limit
    return results


if __name__ == "__main__":
    path = "Volumes/eng_rag/poc/raw_docs/nasa_ksc_gp_435_engineering_drawing_practices.pdf"
    results = parse_document(path)

    # Save the output so chunking can be re-run without calling the API again
    with open("data/parsed.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(results)} parts to data/parsed.json")
