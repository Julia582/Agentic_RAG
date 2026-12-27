
import json
import multiprocessing as mp
import traceback
from pathlib import Path
from datetime import datetime


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = PROJECT_ROOT / "data" / "raw"

OUTPUT_JSONL = PROJECT_ROOT / "data" / "processed" / "extracted_jsonl"
OUTPUT_JSON = PROJECT_ROOT / "data" / "processed" / "extracted_json"
OUTPUT_TXT = PROJECT_ROOT / "data" / "processed" / "cleaned_text"

TIME_LIMIT_SECONDS = 600  # 10 minutes per PDF


# ============================================================
# PDF DETECTION - NO DUPLICATES
# ============================================================

def find_pdfs():

    if not INPUT_DIR.exists():
        print(f"Input folder not found: {INPUT_DIR}")
        return []

    # Search recursively and count unique PDF paths
    pdf_files = sorted(
        {
            path.resolve()
            for path in INPUT_DIR.rglob("*")
            if path.is_file() and path.suffix.lower() == ".pdf"
        },
        key=lambda p: str(p).lower()
    )

    print("\n" + "=" * 60)
    print("PDF DETECTION REPORT")
    print("=" * 60)

    for index, pdf in enumerate(pdf_files, start=1):
        print(f"{index}. {pdf.relative_to(INPUT_DIR.resolve())}")

    print("-" * 60)
    print(f"UNIQUE PDF FILES FOUND: {len(pdf_files)}")
    print("=" * 60)

    return pdf_files


# ============================================================
# WORKER: PROCESS ONE PDF
# ============================================================

def process_pdf(pdf_path, input_root):

    try:

        from docling.document_converter import (
            DocumentConverter,
            PdfFormatOption
        )

        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions

        pdf_path = Path(pdf_path)
        input_root = Path(input_root)

        print(f"\nProcessing: {pdf_path.name}", flush=True)

        # ----------------------------------------------------
        # DOCLING CONFIGURATION
        # ----------------------------------------------------

        pipeline_options = PdfPipelineOptions()

        pipeline_options.do_ocr = False
        pipeline_options.generate_page_images = False
        pipeline_options.generate_picture_images = False

        converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    pipeline_options=pipeline_options
                )
            }
        )

        # ----------------------------------------------------
        # CONVERT PDF
        # ----------------------------------------------------

        result = converter.convert(str(pdf_path))
        doc = result.document

        page_count = len(doc.pages)

        if page_count == 0:
            raise ValueError("No pages detected in PDF.")

        # ----------------------------------------------------
        # OUTPUT PATHS
        # ----------------------------------------------------

        relative_path = pdf_path.relative_to(input_root)

        relative_folder = relative_path.parent
        file_stem = pdf_path.stem

        jsonl_path = (
            OUTPUT_JSONL / relative_folder / f"{file_stem}.jsonl"
        )

        json_path = (
            OUTPUT_JSON / relative_folder / f"{file_stem}.json"
        )

        txt_path = (
            OUTPUT_TXT / relative_folder / f"{file_stem}.txt"
        )

        for path in [jsonl_path, json_path, txt_path]:
            path.parent.mkdir(parents=True, exist_ok=True)

        # ----------------------------------------------------
        # CREATE EMPTY PAGE RECORDS
        # ----------------------------------------------------

        page_contents = {
            page_no: []
            for page_no in range(1, page_count + 1)
        }

        # ----------------------------------------------------
        # EXTRACT PAGE-WISE CONTENT
        # ----------------------------------------------------

        for item, level in doc.iterate_items():

            label = getattr(item, "label", "")

            label = getattr(
                label,
                "value",
                str(label)
            ).lower()

            # Ignore headers, footers and pictures
            if label in (
                "page_header",
                "page_footer",
                "picture"
            ):
                continue

            item_text = ""

            # Table extraction
            if label == "table":

                try:
                    item_text = item.export_to_markdown(doc=doc)

                except Exception:
                    item_text = getattr(item, "text", "") or ""

            else:

                item_text = getattr(item, "text", "") or ""

            item_text = str(item_text).strip()

            if not item_text:
                continue

            # Get page provenance
            provenance = getattr(item, "prov", None) or []

            for prov in provenance:

                page_no = getattr(prov, "page_no", None)

                if page_no in page_contents:
                    page_contents[page_no].append(item_text)

        # ----------------------------------------------------
        # BUILD PAGE RECORDS
        # ----------------------------------------------------

        page_records = []

        for page_no in range(1, page_count + 1):

            page_text = "\n\n".join(
                page_contents[page_no]
            )

            page_records.append({
                "document_id": file_stem,
                "filename": pdf_path.name,
                "page": page_no,
                "text": page_text
            })

        # ----------------------------------------------------
        # SAVE JSONL
        # ONE LINE = ONE PAGE
        # ----------------------------------------------------

        with open(
            jsonl_path,
            "w",
            encoding="utf-8"
        ) as f:

            for record in page_records:

                f.write(
                    json.dumps(
                        record,
                        ensure_ascii=False
                    ) + "\n"
                )

        # ----------------------------------------------------
        # SAVE COMPLETE JSON
        # ONE JSON = ONE PDF
        # ----------------------------------------------------

        complete_json = {
            "document_id": file_stem,
            "filename": pdf_path.name,
            "total_pages": page_count,
            "extraction_tool": "Docling",
            "extracted_at": datetime.now().isoformat(),
            "pages": page_records
        }

        with open(
            json_path,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                complete_json,
                f,
                ensure_ascii=False,
                indent=2
            )

        # ----------------------------------------------------
        # SAVE TXT
        # ----------------------------------------------------

        with open(
            txt_path,
            "w",
            encoding="utf-8"
        ) as f:

            for record in page_records:

                f.write("\n" + "=" * 30 + "\n")
                f.write(f"PAGE {record['page']}\n")
                f.write("=" * 30 + "\n\n")

                f.write(record["text"])
                f.write("\n")

        print(f"SUCCESS: {pdf_path.name}", flush=True)
        print(f"Pages extracted: {page_count}", flush=True)

    except Exception:

        traceback.print_exc()
        raise


# ============================================================
# MAIN
# ============================================================

def main():

    pdf_files = find_pdfs()

    if not pdf_files:
        print("No PDF files found.")
        return

    OUTPUT_JSONL.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.mkdir(parents=True, exist_ok=True)
    OUTPUT_TXT.mkdir(parents=True, exist_ok=True)

    successful = 0
    failed = 0
    skipped = 0

    print("\nSTARTING DOCLING EXTRACTION")
    print(f"Total unique PDFs: {len(pdf_files)}")

    for index, pdf_path in enumerate(pdf_files, start=1):

        print("\n" + "-" * 60)
        print(f"PDF {index}/{len(pdf_files)}: {pdf_path.name}")
        print("-" * 60)

        process = mp.Process(
            target=process_pdf,
            args=(pdf_path, INPUT_DIR.resolve())
        )

        process.start()

        process.join(TIME_LIMIT_SECONDS)

        if process.is_alive():

            print(
                f"TIME LIMIT EXCEEDED: {pdf_path.name}"
            )

            process.terminate()
            process.join()

            skipped += 1

        elif process.exitcode == 0:

            successful += 1

        else:

            print(f"FAILED: {pdf_path.name}")
            failed += 1

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("FINAL EXTRACTION SUMMARY")
    print("=" * 60)

    print(f"Total PDFs detected : {len(pdf_files)}")
    print(f"Successful          : {successful}")
    print(f"Failed              : {failed}")
    print(f"Skipped             : {skipped}")

    print("=" * 60)


if __name__ == "__main__":

    mp.freeze_support()
    main()
