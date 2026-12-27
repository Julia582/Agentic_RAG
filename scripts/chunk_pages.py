
import json
import re
import os
from pathlib import Path

from openai import OpenAI
from dotenv import load_dotenv


# =====================================================
# 1. PROJECT PATHS
# =====================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "cleaned_json"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "chunk_clean_json"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# 2. OPENAI CONFIGURATION
# =====================================================

load_dotenv(PROJECT_DIR / ".env")

API_KEY = os.getenv("OPENAI_API_KEY")

if not API_KEY:
    raise ValueError(
        "OPENAI_API_KEY not found in .env file."
    )

client = OpenAI(
    api_key=API_KEY,
    timeout=120.0,
    max_retries=1
)

MODEL_NAME = "gpt-4o-mini"


# =====================================================
# 3. HELPER FUNCTIONS
# =====================================================

def safe_id(value):

    value = str(value)

    return re.sub(
        r"[^A-Za-z0-9_-]+",
        "_",
        value
    )


def get_industry(document, source_file):

    industry = document.get("industry")

    if industry:
        return industry

    relative_path = source_file.relative_to(INPUT_DIR)

    if len(relative_path.parts) > 1:
        return relative_path.parts[0]

    return "UNKNOWN"


def get_output_path(source_file):

    relative_path = source_file.relative_to(INPUT_DIR)

    output_subfolder = OUTPUT_DIR / relative_path.parent

    output_subfolder.mkdir(
        parents=True,
        exist_ok=True
    )

    return (
        output_subfolder
        / f"{source_file.stem}_chunk_clean.json"
    )


# =====================================================
# 4. SEMANTIC CHUNKING USING GPT
# =====================================================

def chunk_page(page_text, page_number):

    prompt = f"""
You are an expert semantic document chunking system
for an enterprise knowledge management RAG application.

Split the supplied page into meaningful semantic chunks.

RULES:

1. Use heading-aware and paragraph-aware chunking.
2. Do not use rigid fixed-size splitting.
3. Aim for approximately 450 words per chunk where practical.
4. Keep related paragraphs together.
5. Keep tables intact.
6. Do not split numbered policy clauses unnecessarily.
7. Preserve the original wording exactly.
8. Do not summarize or rewrite.
9. Do not invent information.
10. Do not omit meaningful content.
11. Keep short sections together.
12. Return an empty chunks array only if no meaningful
    content exists.

Return valid JSON in this format:

{{
    "chunks": [
        {{
            "section_title": "Section heading",
            "chunk_text": "Original text..."
        }}
    ]
}}

PAGE NUMBER: {page_number}

PAGE TEXT:
{page_text}
"""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a precise semantic "
                    "document chunking assistant."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        response_format={
            "type": "json_object"
        },
        temperature=0
    )

    result = json.loads(
        response.choices[0].message.content
    )

    return result.get("chunks", [])


# =====================================================
# 5. PROCESS ONE PDF JSON
# =====================================================

def process_document(source_file):

    print("\n" + "=" * 60)
    print(f"Processing: {source_file.name}")
    print("=" * 60)

    # Read input JSON
    try:

        with open(
            source_file,
            "r",
            encoding="utf-8"
        ) as file:

            document = json.load(file)

    except Exception as error:

        print(f"Unable to read JSON: {error}")
        return

    # Extract document information
    document_id = document.get(
        "document_id",
        safe_id(source_file.stem)
    )

    filename = document.get(
        "filename",
        source_file.stem + ".pdf"
    )

    industry = get_industry(
        document,
        source_file
    )

    pages = document.get("pages", [])

    if not isinstance(pages, list):

        print("Invalid pages structure.")
        return

    all_chunks = []

    global_chunk_index = 0

    # -------------------------------------------------
    # Process every page independently
    # -------------------------------------------------

    for page_data in pages:

        page_number = page_data.get("page")

        if page_number is None:

            print("Skipping page without page number.")
            continue

        page_text = (
            page_data.get("text")
            or page_data.get("text_clean")
            or ""
        ).strip()

        if not page_text:

            print(f"Page {page_number}: Empty. Skipping.")
            continue

        print(f"Page {page_number}: Sending to GPT...")

        try:

            page_chunks = chunk_page(
                page_text,
                page_number
            )

            if not isinstance(page_chunks, list):

                raise ValueError(
                    "GPT returned an invalid chunks list."
                )

            page_chunk_index = 0

            for chunk in page_chunks:

                if not isinstance(chunk, dict):
                    continue

                chunk_text = str(
                    chunk.get("chunk_text", "")
                ).strip()

                if not chunk_text:
                    continue

                page_chunk_index += 1
                global_chunk_index += 1

                section_title = chunk.get(
                    "section_title",
                    "Untitled Section"
                )

                chunk_id = (
                    f"{safe_id(document_id)}"
                    f"_P{int(page_number):03d}"
                    f"_C{page_chunk_index:02d}"
                )

                chunk_record = {

                    "chunk_id": chunk_id,

                    "document_id": document_id,

                    "industry": industry,

                    "filename": filename,

                    "page_start": int(page_number),

                    "page_end": int(page_number),

                    "section_title": section_title,

                    "chunk_text": chunk_text,

                    "chunk_method": "heading_aware",

                    "chunk_index": global_chunk_index
                }

                all_chunks.append(chunk_record)

            print(
                f"Page {page_number}: "
                f"{page_chunk_index} chunks created."
            )

        except Exception as error:

            print(
                f"Page {page_number} failed: {error}"
            )

            continue

    # -------------------------------------------------
    # Save only JSON output
    # -------------------------------------------------

    output_file = get_output_path(source_file)

    try:

        with open(
            output_file,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                all_chunks,
                file,
                indent=4,
                ensure_ascii=False
            )

        print("\nPDF processing completed.")

        print(f"Total chunks: {len(all_chunks)}")

        print(f"Saved JSON: {output_file}")

    except Exception as error:

        print(f"Output saving failed: {error}")


# =====================================================
# 6. FIND ALL JSON FILES AND SKIP COMPLETED ONES
# =====================================================

def main():

    print("\nADAPTIVE RAG - SEMANTIC CHUNKING")

    print("=" * 60)

    if not INPUT_DIR.exists():

        print(f"Input folder not found: {INPUT_DIR}")
        return

    # Find JSON files inside all nested folders
    json_files = sorted(
        INPUT_DIR.rglob("*.json")
    )

    print(f"\nTotal input JSON files: {len(json_files)}")

    if not json_files:

        print("No JSON files found.")
        return

    processed_count = 0
    skipped_count = 0

    # -------------------------------------------------
    # Process next unprocessed PDF
    # -------------------------------------------------

    for source_file in json_files:

        output_file = get_output_path(source_file)

        # Skip already processed documents
        if output_file.exists():

            try:

                with open(
                    output_file,
                    "r",
                    encoding="utf-8"
                ) as file:

                    existing_data = json.load(file)

                if isinstance(existing_data, list):

                    print(
                        f"\nAlready processed: "
                        f"{source_file.name}"
                    )

                    skipped_count += 1
                    continue

            except Exception:

                print(
                    f"\nExisting output is invalid. "
                    f"Reprocessing: {source_file.name}"
                )

        process_document(source_file)

        # Count only if output was successfully created
        if output_file.exists():

            try:

                with open(
                    output_file,
                    "r",
                    encoding="utf-8"
                ) as file:

                    saved_data = json.load(file)

                if isinstance(saved_data, list):
                    processed_count += 1

            except Exception:
                pass

    # -------------------------------------------------
    # Final summary
    # -------------------------------------------------

    print("\n" + "=" * 60)

    print("CHUNKING SUMMARY")

    print("=" * 60)

    print(f"Total input PDFs: {len(json_files)}")

    print(f"Newly processed: {processed_count}")

    print(f"Already processed/skipped: {skipped_count}")

    print("\nOnly JSON outputs were generated.")

    print("=" * 60)


# =====================================================
# 7. EXECUTION
# =====================================================

if __name__ == "__main__":

    main()
