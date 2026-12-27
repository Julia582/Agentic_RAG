
import os
import json
import random
from pathlib import Path
from collections import Counter

from dotenv import load_dotenv
from openai import OpenAI


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHUNK_FOLDER = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "chunk_clean_json"
)

OUTPUT_FOLDER = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "evaluation"
)

OUTPUT_FILE = OUTPUT_FOLDER / "evaluation_queries.json"

MODEL_NAME = "gpt-4o-mini"

# Number of chunks sampled from each PDF
CHUNKS_PER_PDF = 3

# Keep the sample reproducible
RANDOM_SEED = 42

# Maximum characters sent per chunk
MAX_CHUNK_CHARACTERS = 2500


# ============================================================
# 2. LOAD API KEY
# ============================================================

load_dotenv(PROJECT_ROOT / ".env")

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError(
        "OPENAI_API_KEY not found. "
        "Add it to your project's .env file."
    )

client = OpenAI(api_key=api_key)


# ============================================================
# 3. LOAD CHUNK JSON FILES
# ============================================================

def load_chunk_files(folder):

    json_files = list(folder.rglob("*.json"))

    if not json_files:
        raise FileNotFoundError(
            f"No JSON files found inside: {folder}"
        )

    all_chunks = []

    for file_path in json_files:

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            # Support either a list of chunks or one chunk object
            if isinstance(data, list):
                chunks = data

            elif isinstance(data, dict):

                if "chunk_id" in data:
                    chunks = [data]

                elif "chunks" in data and isinstance(data["chunks"], list):
                    chunks = data["chunks"]

                else:
                    print(f"Skipping unsupported JSON: {file_path}")
                    continue

            else:
                print(f"Skipping invalid JSON structure: {file_path}")
                continue

            valid_chunks = []

            for chunk in chunks:

                if not isinstance(chunk, dict):
                    continue

                if not chunk.get("chunk_text"):
                    continue

                valid_chunks.append(chunk)

            if valid_chunks:
                all_chunks.append(
                    {
                        "file_name": file_path.name,
                        "chunks": valid_chunks
                    }
                )

                print(
                    f"Loaded {len(valid_chunks)} chunks: "
                    f"{file_path.name}"
                )

        except Exception as e:
            print(f"Error reading {file_path}: {e}")

    return all_chunks


# ============================================================
# 4. SAMPLE CHUNKS FROM EACH PDF
# ============================================================

def sample_chunks(pdf_files):

    random.seed(RANDOM_SEED)

    sampled_chunks = []

    for pdf in pdf_files:

        chunks = pdf["chunks"]

        number_to_sample = min(
            CHUNKS_PER_PDF,
            len(chunks)
        )

        selected = random.sample(
            chunks,
            number_to_sample
        )

        for chunk in selected:

            chunk_text = str(
                chunk.get("chunk_text", "")
            )[:MAX_CHUNK_CHARACTERS]

            sampled_chunks.append(
                {
                    "chunk_id": chunk.get("chunk_id"),
                    "document_id": chunk.get("document_id"),
                    "industry": chunk.get("industry"),
                    "filename": chunk.get(
                        "filename",
                        pdf["file_name"]
                    ),
                    "page_start": chunk.get("page_start"),
                    "page_end": chunk.get("page_end"),
                    "section_title": chunk.get("section_title"),
                    "chunk_text": chunk_text
                }
            )

    return sampled_chunks


# ============================================================
# 5. PREPARE EVIDENCE FOR THE LLM
# ============================================================

def prepare_evidence(chunks):

    evidence = []

    for chunk in chunks:

        evidence.append(
            {
                "chunk_id": chunk["chunk_id"],
                "document_id": chunk["document_id"],
                "filename": chunk["filename"],
                "industry": chunk["industry"],
                "page_start": chunk["page_start"],
                "page_end": chunk["page_end"],
                "section_title": chunk["section_title"],
                "chunk_text": chunk["chunk_text"]
            }
        )

    return evidence


# ============================================================
# 6. GENERATE EVALUATION QUESTIONS
# ============================================================

def generate_questions(evidence):

    prompt = f"""
You are an expert evaluation dataset creator
for an Enterprise Retrieval-Augmented Generation system.

Generate exactly 30 evaluation questions using ONLY
the evidence provided below.

EVALUATION QUESTION DISTRIBUTION:

1. 10 simple questions
   - Direct factual questions
   - Names, dates, values, definitions
   - Numerical lookups

2. 10 moderate questions
   - Summarization
   - Information synthesis
   - Comparisons supported by the evidence

3. 7 complex questions
   - Multi-step reasoning
   - Questions requiring multiple pieces of evidence
   - Cross-document questions ONLY when the evidence
     actually supports them

4. 3 insufficient-evidence questions
   - Ask questions that cannot be answered using
     the supplied evidence.
   - Do not invent answers.
   - Mark these as answerable=false.
   - These are candidates requiring later verification
     against the complete document collection.

IMPORTANT RULES:

- Do not invent facts, figures, dates, or document IDs.
- Every answerable question must have a gold answer.
- Use exact chunk_id values from the supplied evidence.
- Use exact document_id values from the supplied evidence.
- A question can cite multiple chunks.
- Complex questions should require reasoning, not merely
  complicated wording.
- Do not create unsupported cross-document comparisons.
- For insufficient-evidence questions, use an empty
  gold_docs array and an empty gold_chunk_ids array.
- For insufficient-evidence questions, gold_answer must be
  "INSUFFICIENT_EVIDENCE".

OUTPUT FORMAT:

Return valid JSON in this exact structure:

{{
  "questions": [
    {{
      "query_id": "Q001",
      "question": "Question text",
      "gold_answer": "Correct answer",
      "gold_docs": ["document_id"],
      "gold_chunk_ids": ["chunk_id"],
      "complexity": "simple",
      "query_type": "fact_lookup",
      "answerable": true,
      "evaluation_note": "Why this question belongs to this category"
    }}
  ]
}}

Allowed complexity values:
simple, moderate, complex

Allowed query_type values:
fact_lookup, numerical, synthesis, comparison,
multi_hop, unanswerable

For answerable questions:
- gold_docs and gold_chunk_ids must not be empty.

For insufficient-evidence questions:
- complexity must be moderate or complex.
- query_type must be unanswerable.
- answerable must be false.

Generate exactly:
10 simple + 10 moderate + 7 complex answerable
+ 3 insufficient-evidence questions.

EVIDENCE:

{json.dumps(evidence, ensure_ascii=False)}
"""

    print("\nSending evidence to OpenAI...")
    print("Generating 30 evaluation questions...")

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "You create accurate RAG evaluation datasets. "
                    "Never invent evidence or source identifiers."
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
        temperature=0.2
    )

    result = json.loads(
        response.choices[0].message.content
    )

    return result, response.usage


# ============================================================
# 7. VALIDATE GENERATED QUESTIONS
# ============================================================

def validate_questions(result, sampled_chunks):

    questions = result.get("questions", [])

    valid_chunk_ids = {
        chunk["chunk_id"]
        for chunk in sampled_chunks
        if chunk.get("chunk_id")
    }

    valid_document_ids = {
        chunk["document_id"]
        for chunk in sampled_chunks
        if chunk.get("document_id")
    }

    errors = []

    if len(questions) != 30:
        errors.append(
            f"Expected 30 questions, received {len(questions)}"
        )

    query_ids = [
        q.get("query_id")
        for q in questions
    ]

    if len(query_ids) != len(set(query_ids)):
        errors.append("Duplicate query IDs found.")

    for question in questions:

        query_id = question.get("query_id", "UNKNOWN")

        if not question.get("question"):
            errors.append(f"{query_id}: Missing question.")

        if question.get("answerable") is True:

            if not question.get("gold_chunk_ids"):
                errors.append(
                    f"{query_id}: Missing gold chunk IDs."
                )

            if not question.get("gold_docs"):
                errors.append(
                    f"{query_id}: Missing gold document IDs."
                )

            for chunk_id in question.get("gold_chunk_ids", []):
                if chunk_id not in valid_chunk_ids:
                    errors.append(
                        f"{query_id}: Unknown chunk ID {chunk_id}"
                    )

            for doc_id in question.get("gold_docs", []):
                if doc_id not in valid_document_ids:
                    errors.append(
                        f"{query_id}: Unknown document ID {doc_id}"
                    )

        else:

            if question.get("gold_chunk_ids") != []:
                errors.append(
                    f"{query_id}: Unanswerable question "
                    "should have empty gold_chunk_ids."
                )

            if question.get("gold_docs") != []:
                errors.append(
                    f"{query_id}: Unanswerable question "
                    "should have empty gold_docs."
                )

    if errors:
        print("\nVALIDATION WARNINGS:")
        for error in errors:
            print("-", error)

        return False

    print("\nBasic validation passed.")
    return True


# ============================================================
# 8. SAVE JSON OUTPUT
# ============================================================

def save_questions(result):

    OUTPUT_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            result,
            f,
            indent=4,
            ensure_ascii=False
        )

    print(f"\nSaved evaluation dataset:")
    print(OUTPUT_FILE)


# ============================================================
# 9. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 60)
    print("ADAPTIVE COST-AWARE AGENTIC RAG")
    print("Evaluation Query Dataset Generator")
    print("=" * 60)

    print("\nStep 1: Loading chunk JSON files...")

    pdf_files = load_chunk_files(CHUNK_FOLDER)

    print(f"\nTotal JSON files loaded: {len(pdf_files)}")

    if not pdf_files:
        raise RuntimeError("No usable chunk JSON files found.")

    print("\nStep 2: Sampling chunks...")

    sampled_chunks = sample_chunks(pdf_files)

    print(f"Total sampled chunks: {len(sampled_chunks)}")

    print("\nStep 3: Preparing evidence...")

    evidence = prepare_evidence(sampled_chunks)

    print("\nStep 4: Generating questions...")

    result, usage = generate_questions(evidence)

    print("\nStep 5: Validating questions...")

    is_valid = validate_questions(
        result,
        sampled_chunks
    )

    if not is_valid:
        print(
            "\nThe generated dataset has validation warnings. "
            "Inspect the output before using it."
        )

    print("\nStep 6: Saving dataset...")

    save_questions(result)

    questions = result.get("questions", [])

    print("\nQUESTION DISTRIBUTION:")

    print(
        "Complexity:",
        dict(Counter(q["complexity"] for q in questions))
    )

    print(
        "Query types:",
        dict(Counter(q["query_type"] for q in questions))
    )

    print("\nTOKEN USAGE:")
    print("Input tokens:", usage.prompt_tokens)
    print("Output tokens:", usage.completion_tokens)
    print("Total tokens:", usage.total_tokens)

    print("\nCompleted!")


if __name__ == "__main__":
    main()
