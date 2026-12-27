
"""
CLEANED TXT TO CLEANED JSON
---------------------------
Features:
1. Batch processes cleaned TXT files.
2. Preserves metadata from extracted JSON.
3. Preserves page numbers from TXT headers.
4. Keeps empty page records.
5. Detects duplicate, missing and out-of-order pages.
6. Detects empty and suspiciously short pages.
7. Creates a CSV anomaly report.
8. Does not overwrite original files.

Expected TXT page format:

==============================
PAGE 1
==============================
Page content here.

==============================
PAGE 2
==============================

==============================
PAGE 3
==============================
Page content here.
"""

import json
import re
import csv
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter


# =====================================================
# 1. CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

CLEANED_TXT_DIR = BASE_DIR / "data" / "processed" / "cleaned_text"
EXTRACTED_JSON_DIR = BASE_DIR / "data" / "processed" / "extracted_json"
OUTPUT_JSON_DIR = BASE_DIR / "data" / "processed" / "cleaned_json"
LOG_DIR = BASE_DIR / "data" / "processed" / "logs"

ANOMALY_REPORT = LOG_DIR / "json_anomaly_report.csv"

# A page with fewer characters than this is flagged.
# It is NOT deleted.
SHORT_PAGE_LIMIT = 30

# Supported page header formats.
PAGE_HEADER_RE = re.compile(
    r"(?im)^[ \t]*(?:=+[ \t]*\r?\n)?"
    r"[ \t]*PAGE[ \t]+(?:NO\.?[ \t]*)?(\d+)[ \t]*"
    r"(?:\r?\n|$)"
    r"(?:[ \t]*=+[ \t]*(?:\r?\n|$))?"
)


# =====================================================
# 2. TEXT NORMALIZATION
# =====================================================

def normalize_text(text):

    text = text.replace("\ufeff", "")
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    lines = [line.rstrip() for line in text.split("\n")]

    text = "\n".join(lines).strip()

    # Remove only excessive blank lines.
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove leftover separator lines around page boundaries.
    text = re.sub(
        r"(?m)^[ \t]*={3,}[ \t]*$",
        "",
        text
    )

    return text.strip()


# =====================================================
# 3. SPLIT TXT INTO PAGE RECORDS
# =====================================================

def split_into_pages(content):

    matches = list(PAGE_HEADER_RE.finditer(content))

    if not matches:
        raise ValueError(
            "No PAGE headers found. "
            "Check the cleaned TXT page-header format."
        )

    pages = []

    for index, match in enumerate(matches):

        page_number = int(match.group(1))

        start = match.end()

        if index + 1 < len(matches):
            end = matches[index + 1].start()
        else:
            end = len(content)

        page_text = normalize_text(content[start:end])

        pages.append({
            "page_number": page_number,
            "text": page_text
        })

    return pages


# =====================================================
# 4. ANOMALY DETECTION
# =====================================================

def check_anomalies(pages, expected_total=None):

    anomalies = []
    warnings = []

    numbers = [p["page_number"] for p in pages]

    # Duplicate page numbers
    counts = Counter(numbers)

    duplicates = [
        number for number, count in counts.items()
        if count > 1
    ]

    if duplicates:
        anomalies.append(
            f"Duplicate page numbers: {duplicates}"
        )

    # Page order
    if numbers != sorted(numbers):
        warnings.append(
            "Page numbers are not in ascending order."
        )

    # Missing pages between first and last page
    if numbers:

        unique_numbers = sorted(set(numbers))

        missing = sorted(
            set(range(unique_numbers[0], unique_numbers[-1] + 1))
            - set(unique_numbers)
        )

        if missing:
            warnings.append(
                f"Missing page numbers: {missing}"
            )

        # Compare against expected page count from template.
        if expected_total is not None:

            if unique_numbers[-1] > expected_total:
                anomalies.append(
                    f"Page number exceeds expected total "
                    f"({expected_total})."
                )

            missing_expected = sorted(
                set(range(1, expected_total + 1))
                - set(unique_numbers)
            )

            if missing_expected:
                warnings.append(
                    f"Pages absent from TXT: {missing_expected}"
                )

    # Empty and short page detection
    for page in pages:

        number = page["page_number"]
        text = page["text"]

        if not text:
            warnings.append(
                f"Page {number}: empty text."
            )

        elif len(text) < SHORT_PAGE_LIMIT:
            warnings.append(
                f"Page {number}: suspiciously short text "
                f"({len(text)} characters)."
            )

    return anomalies, warnings


# =====================================================
# 5. PRESERVE TEMPLATE METADATA
# =====================================================

def create_cleaned_json(template, pages):

    result = {
        key: value
        for key, value in template.items()
        if key not in ("pages", "total_pages",
                       "extraction_tool", "extracted_at")
    }

    result["total_pages"] = len(pages)
    result["extraction_tool"] = "cleaned_text"
    result["extracted_at"] = datetime.now(
        timezone.utc
    ).isoformat()

    template_pages = template.get("pages", [])

    # Identify the page-number field used in the sample JSON.
    page_key = "page"

    if template_pages and isinstance(template_pages[0], dict):
        if "page_number" in template_pages[0]:
            page_key = "page_number"
        elif "page" in template_pages[0]:
            page_key = "page"

    # Preserve existing page metadata where available.
    template_page_map = {}

    for record in template_pages:

        if not isinstance(record, dict):
            continue

        number = record.get("page_number", record.get("page"))

        if isinstance(number, int):
            template_page_map[number] = record

    cleaned_records = []

    for page in pages:

        number = page["page_number"]

        # Start with existing page-level metadata if available.
        record = dict(template_page_map.get(number, {}))

        record["document_id"] = result.get("document_id")
        record["filename"] = result.get("filename")

        # Use the sample JSON's original page field.
        record[page_key] = number

        # Remove the alternative page field to avoid ambiguity.
        alternative_key = (
            "page_number" if page_key == "page" else "page"
        )
        record.pop(alternative_key, None)

        record["text"] = page["text"]

        cleaned_records.append(record)

    result["pages"] = cleaned_records

    return result


# =====================================================
# 6. PROCESS ONE DOCUMENT
# =====================================================

def process_document(txt_path, template_path, output_path):

    with txt_path.open("r", encoding="utf-8-sig") as file:
        content = file.read()

    with template_path.open("r", encoding="utf-8-sig") as file:
        template = json.load(file)

    if not isinstance(template, dict):
        raise ValueError("Template JSON must contain an object.")

    required = ["document_id", "filename", "pages"]

    for key in required:
        if key not in template:
            raise ValueError(
                f"Template is missing required field: {key}"
            )

    if not isinstance(template["pages"], list):
        raise ValueError("'pages' must be a JSON array.")

    expected_total = template.get("total_pages")

    if not isinstance(expected_total, int) or expected_total <= 0:
        expected_total = len(template["pages"]) or None

    pages = split_into_pages(content)

    anomalies, warnings = check_anomalies(
        pages,
        expected_total
    )

    cleaned_json = create_cleaned_json(
        template,
        pages
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_path.open("w", encoding="utf-8") as file:

        json.dump(
            cleaned_json,
            file,
            ensure_ascii=False,
            indent=2
        )

        file.write("\n")

    # Validate that the output JSON can be reopened.
    with output_path.open("r", encoding="utf-8") as file:
        json.load(file)

    empty_pages = sum(
        not page["text"] for page in pages
    )

    return {
        "file": txt_path.name,
        "status": "FAIL" if anomalies else "PASS",
        "total_pages": len(pages),
        "empty_pages": empty_pages,
        "anomaly_count": len(anomalies),
        "warning_count": len(warnings),
        "anomalies": anomalies,
        "warnings": warnings
    }


# =====================================================
# 7. BATCH PROCESSING
# =====================================================

def main():

    OUTPUT_JSON_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    LOG_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    txt_files = sorted(CLEANED_TXT_DIR.rglob("*.txt"))

    if not txt_files:
        print("No cleaned TXT files found.")
        return

    report = []

    print("\nCLEANED TXT TO JSON PROCESSING")
    print("=" * 55)

    print(f"TXT files found: {len(txt_files)}")

    for index, txt_path in enumerate(txt_files, 1):

        relative_path = txt_path.relative_to(CLEANED_TXT_DIR)

        template_path = (
            EXTRACTED_JSON_DIR
            / relative_path.parent
            / f"{txt_path.stem}.json"
        )

        output_path = (
            OUTPUT_JSON_DIR
            / relative_path.parent
            / f"{txt_path.stem}_cleaned.json"
        )

        print(f"\n[{index}/{len(txt_files)}] {txt_path.name}")

        if not template_path.exists():

            print("SKIPPED: Matching extracted JSON template missing.")

            report.append({
                "file": str(relative_path),
                "status": "SKIPPED",
                "total_pages": 0,
                "empty_pages": 0,
                "anomaly_count": 1,
                "warning_count": 0,
                "anomalies": ["Matching template JSON not found."],
                "warnings": []
            })

            continue

        try:

            result = process_document(
                txt_path,
                template_path,
                output_path
            )

            report.append(result)

            print(f"Status       : {result['status']}")
            print(f"Pages        : {result['total_pages']}")
            print(f"Empty pages  : {result['empty_pages']}")
            print(f"Anomalies    : {result['anomaly_count']}")
            print(f"Warnings     : {result['warning_count']}")
            print(f"Output       : {output_path}")

            for item in result["anomalies"]:
                print("ANOMALY:", item)

            for item in result["warnings"]:
                print("WARNING:", item)

        except Exception as error:

            print(f"FAILED: {error}")

            report.append({
                "file": str(relative_path),
                "status": "FAIL",
                "total_pages": 0,
                "empty_pages": 0,
                "anomaly_count": 1,
                "warning_count": 0,
                "anomalies": [str(error)],
                "warnings": []
            })

    # =================================================
    # 8. SAVE ANOMALY REPORT
    # =================================================

    fields = [
        "file",
        "status",
        "total_pages",
        "empty_pages",
        "anomaly_count",
        "warning_count",
        "anomalies",
        "warnings"
    ]

    with ANOMALY_REPORT.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()

        for row in report:

            row = row.copy()

            row["anomalies"] = " | ".join(row["anomalies"])
            row["warnings"] = " | ".join(row["warnings"])

            writer.writerow(row)

    print("\n" + "=" * 55)
    print("PROCESSING COMPLETED")
    print("=" * 55)

    print(f"Total TXT files : {len(txt_files)}")
    print(f"JSON generated  : {sum(r['status'] == 'PASS' for r in report)}")
    print(f"Failed          : {sum(r['status'] == 'FAIL' for r in report)}")
    print(f"Skipped         : {sum(r['status'] == 'SKIPPED' for r in report)}")
    print(f"Anomaly report  : {ANOMALY_REPORT}")


if __name__ == "__main__":
    main()
