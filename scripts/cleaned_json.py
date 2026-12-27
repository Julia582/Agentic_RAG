
import json
import re
from pathlib import Path
from datetime import datetime


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = PROJECT_ROOT / "data" / "processed" / "cleaned_text"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "cleaned_json"


# ============================================================
# TEXT CLEANING
# ============================================================

def clean_text(text):

    cleaned_lines = []

    for line in text.splitlines():

        line = line.strip()

        if not line:
            continue

        # Remove standalone page labels such as Page 5 or 5 of 100
        if re.fullmatch(
            r"(?:page\s*)?\d+(?:\s+of\s+\d+)?",
            line,
            flags=re.IGNORECASE
        ):
            continue

        # Remove lines containing only decorative characters
        if re.fullmatch(r"[.\-_=*•·|: \t]+", line):
            continue

        # Remove dotted leaders
        line = re.sub(r"\.{3,}", " ", line)

        # Remove repeated decorative separators
        line = re.sub(r"[-_=]{3,}", " ", line)

        # Normalize spaces
        line = re.sub(r"[ \t]+", " ", line)

        line = line.strip()

        if line:
            cleaned_lines.append(line)

    # Remove consecutive duplicate lines
    final_lines = []

    for line in cleaned_lines:

        if not final_lines or line != final_lines[-1]:
            final_lines.append(line)

    return "\n".join(final_lines).strip()


# ============================================================
# EXTRACT PAGE SECTIONS
# ============================================================

def extract_pages(text):

    pattern = (
        r"={10,}\s*PAGE\s+(\d+)\s*={10,}\s*"
        r"(.*?)(?=\n\s*={10,}\s*PAGE\s+\d+\s*={10,}|\Z)"
    )

    return re.findall(
        pattern,
        text,
        flags=re.DOTALL | re.IGNORECASE
    )


# ============================================================
# DETERMINE INDUSTRY
# ============================================================

def get_industry(relative_path):

    # Assumes the first subfolder represents the industry
    if len(relative_path.parts) > 1:
        return relative_path.parts[0].lower()

    return "unknown"


# ============================================================
# CONVERT ONE TXT FILE INTO JSON
# ============================================================

def convert_txt_to_json(txt_path):

    try:

        print(f"\nProcessing: {txt_path.name}")

        # Read original cleaned TXT
        raw_text = txt_path.read_text(
            encoding="utf-8-sig"
        )

        # Identify page boundaries
        matches = extract_pages(raw_text)

        if not matches:
            print("SKIPPED: Page separators not found.")
            return False

        # Preserve relative folder structure
        relative_path = txt_path.relative_to(INPUT_DIR)

        industry = get_industry(relative_path)

        # Original PDF metadata
        filename = txt_path.stem + ".pdf"

        source_file = (
            relative_path.parent / filename
        ).as_posix()

        # Create unique document ID
        document_id = (
            relative_path.with_suffix("")
            .as_posix()
            .replace("/", "_")
        )

        page_records = []

        for page_number, page_text in matches:

            # Clean page content without changing its page number
            cleaned_page_text = clean_text(page_text)

            page_records.append({

                "document_id": document_id,

                "filename": filename,

                "page": int(page_number),

                "industry": industry,

                "source_file": source_file,

                "text": cleaned_page_text

            })

        # Complete JSON structure
        complete_json = {

            "document_id": document_id,

            "filename": filename,

            "industry": industry,

            "source_file": source_file,

            "total_pages": len(page_records),

            "extraction_tool": "Docling",

            "conversion_source": "Cleaned TXT",

            "cleaning_applied": True,

            "converted_at": datetime.now().isoformat(),

            "pages": page_records

        }

        # Output path
        output_path = (
            OUTPUT_DIR /
            relative_path.parent /
            f"{txt_path.stem}.json"
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        # Save JSON
        with open(
            output_path,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                complete_json,
                f,
                ensure_ascii=False,
                indent=2
            )

        print(f"SUCCESS: {output_path}")
        print(f"Industry: {industry}")
        print(f"Pages converted: {len(page_records)}")

        return True

    except Exception as e:

        print(f"FAILED: {txt_path.name}")
        print(f"Error: {e}")

        return False


# ============================================================
# MAIN
# ============================================================

def main():

    if not INPUT_DIR.exists():

        print(f"Input folder not found: {INPUT_DIR}")
        return

    # Find all TXT files
    txt_files = sorted(
        [
            path
            for path in INPUT_DIR.rglob("*")
            if path.is_file()
            and path.suffix.lower() == ".txt"
        ]
    )

    print("=" * 60)
    print("CLEANED TXT TO PAGE-WISE JSON CONVERSION")
    print("=" * 60)

    print(f"TXT files found: {len(txt_files)}")

    if not txt_files:

        print("No TXT files found.")
        return

    successful = 0
    failed = 0

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for index, txt_path in enumerate(txt_files, start=1):

        print(f"\n[{index}/{len(txt_files)}]")

        result = convert_txt_to_json(txt_path)

        if result:
            successful += 1
        else:
            failed += 1

    # Final summary
    print("\n" + "=" * 60)
    print("FINAL CONVERSION SUMMARY")
    print("=" * 60)

    print(f"Total TXT files: {len(txt_files)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")

    print("=" * 60)


if __name__ == "__main__":
    main()
