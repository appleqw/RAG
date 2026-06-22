import sys
import re
import json
import argparse
import asyncio
from pathlib import Path
from typing import Any, Dict, List, Tuple

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lightrag import LightRAG, QueryParam
from lightrag.utils import EmbeddingFunc

from experiments.config import (
    QUESTION_DIR,
    STORAGE_DIR,
    ANSWER_DIR,
    EMBEDDING_DIM,
    QUERY_MODES,
)

from experiments.deepseek_client import deepseek_complete, DEEPSEEK_MODEL
from experiments.local_embedding import local_embedding_func


# ============================================================
# 1. Load questions
# ============================================================

def load_questions(limit: int = 0) -> List[Dict[str, Any]]:
    question_file = QUESTION_DIR / "qasper_questions.jsonl"

    if not question_file.exists():
        raise FileNotFoundError(
            f"Question file not found: {question_file}\n"
            f"Please run experiments/prepare_qasper.py first."
        )

    questions = []

    with open(question_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            questions.append(json.loads(line))

    if not questions:
        raise ValueError(f"No questions found in {question_file}")

    if limit and limit > 0:
        questions = questions[:limit]

    return questions


# ============================================================
# 2. Build LightRAG
# ============================================================

async def build_rag() -> LightRAG:
    if not STORAGE_DIR.exists():
        raise FileNotFoundError(
            f"Storage dir not found: {STORAGE_DIR}\n"
            f"Please run experiments/build_index.py --reset --check_tags first."
        )

    rag = LightRAG(
        working_dir=str(STORAGE_DIR),
        llm_model_func=deepseek_complete,
        embedding_func=EmbeddingFunc(
            embedding_dim=EMBEDDING_DIM,
            func=local_embedding_func,
        ),
    )

    if hasattr(rag, "initialize_storages"):
        result = rag.initialize_storages()
        if asyncio.iscoroutine(result):
            await result

    return rag


# ============================================================
# 3. Query functions
# ============================================================

async def query_answer(rag: LightRAG, question: str, mode: str) -> str:
    """
    正常调用 LightRAG 生成答案。
    """
    result = await rag.aquery(
        question,
        param=QueryParam(mode=mode),
    )
    return str(result).strip()


async def query_context(rag: LightRAG, question: str, mode: str) -> Tuple[str, str]:
    """
    获取 LightRAG 检索上下文。

    返回：
    - context: 检索上下文
    - error: 错误信息，正常为空

    注意：
    如果当前 LightRAG 版本不支持 only_need_context=True，
    就返回空 context，而不是把最终答案伪装成 evidence。
    """
    try:
        result = await rag.aquery(
            question,
            param=QueryParam(mode=mode, only_need_context=True),
        )
        return str(result).strip(), ""

    except TypeError as e:
        return "", f"QueryParam does not support only_need_context=True: {e}"

    except Exception as e:
        return "", f"CONTEXT_ERROR: {e}"


# ============================================================
# 4. Parse retrieved context
# ============================================================

def extract_tag(text: str, tag: str) -> str:
    """
    从 [PARA_ID=xxx] / [SECTION=xxx] / [ROLE=xxx] 中提取值。
    """
    pattern = r"\[" + re.escape(tag) + r"=([^\]]+)\]"
    match = re.search(pattern, text)
    return match.group(1).strip() if match else ""


def remove_qasper_tags(text: str) -> str:
    """
    去掉 QASPER 标签，只保留段落正文。
    """
    text = re.sub(r"\[PARA_ID=[^\]]+\]", "", text)
    text = re.sub(r"\[SECTION=[^\]]+\]", "", text)
    text = re.sub(r"\[ROLE=[^\]]+\]", "", text)
    return text.strip()


def is_kg_noise(text: str) -> bool:
    """
    判断是否是 LightRAG 的实体/关系图谱数据，而不是原文 evidence。
    """
    lower = text.lower().strip()

    noise_patterns = [
        "knowledge graph data (entity)",
        "knowledge graph data (relationship)",
        "-----entities-----",
        "-----relationships-----",
        "entities:",
        "relationships:",
        "```json",
        "```csv",
    ]

    if any(p in lower for p in noise_patterns):
        return True

    # JSON 行里如果是 entity/relation，就不当作原文 evidence
    if lower.startswith("{") and lower.endswith("}"):
        try:
            obj = json.loads(text)
            if any(k in obj for k in ["entity", "src_id", "tgt_id", "source_id", "target_id"]):
                return True
        except Exception:
            pass

    return False


def parse_para_id_blocks(context: str, max_chunks: int = 20) -> List[Dict[str, Any]]:
    """
    优先解析带 [PARA_ID] 的原文段落。
    这是你新版 prepare_qasper.py 生成的格式，最适合做 Evidence-F1 / Recall@K。
    """
    if "[PARA_ID=" not in context:
        return []

    parts = re.split(r"(?=\[PARA_ID=)", context)

    chunks = []

    for idx, part in enumerate(parts):
        part = part.strip()
        if len(part) < 30:
            continue

        if is_kg_noise(part):
            continue

        para_id = extract_tag(part, "PARA_ID")
        section = extract_tag(part, "SECTION")
        role = extract_tag(part, "ROLE")
        text = remove_qasper_tags(part)

        if len(text) < 30:
            continue

        chunks.append({
            "rank": idx + 1,
            "para_id": para_id,
            "section": section,
            "role": role,
            "text": text,
            "raw": part,
            "source_type": "para_id_block",
        })

    return chunks[:max_chunks]


def extract_source_region(context: str) -> str:
    """
    从 LightRAG only_need_context 的输出中提取 source/chunk 区域，
    尽量避开 entity / relationship 区域。
    """
    if not context:
        return ""

    source_markers = [
        "Knowledge Graph Data (Source):",
        "Knowledge Graph Data (Sources):",
        "Knowledge Graph Data (Chunk):",
        "Knowledge Graph Data (Chunks):",
        "Source Documents:",
        "Source Document:",
        "Sources:",
        "Text Chunks:",
        "Retrieved Chunks:",
        "-----Sources-----",
        "-----Source Documents-----",
        "-----Text Chunks-----",
        "-----Chunks-----",
    ]

    lower_context = context.lower()
    start = -1
    matched_marker = ""

    for marker in source_markers:
        idx = lower_context.find(marker.lower())
        if idx != -1:
            start = idx + len(marker)
            matched_marker = marker
            break

    if start == -1:
        return ""

    source_context = context[start:]

    stop_markers = [
        "Knowledge Graph Data (Entity):",
        "Knowledge Graph Data (Entities):",
        "Knowledge Graph Data (Relationship):",
        "Knowledge Graph Data (Relationships):",
        "-----Entities-----",
        "-----Relationships-----",
        "Entities:",
        "Relationships:",
    ]

    lower_source = source_context.lower()
    cut_positions = []

    for marker in stop_markers:
        pos = lower_source.find(marker.lower())
        if pos > 0:
            cut_positions.append(pos)

    if cut_positions:
        source_context = source_context[:min(cut_positions)]

    return source_context.strip()


def parse_json_source_lines(source_context: str, max_chunks: int = 20) -> List[Dict[str, Any]]:
    """
    有些 LightRAG 版本会把 source chunk 以 JSON 行形式返回。
    这里尝试解析 content/text/chunk/source 字段。
    """
    chunks = []

    for idx, line in enumerate(source_context.splitlines()):
        line = line.strip()
        if not line:
            continue

        # 去掉 markdown code fence
        if line.startswith("```") or line.endswith("```"):
            continue

        if not (line.startswith("{") and line.endswith("}")):
            continue

        try:
            obj = json.loads(line)
        except Exception:
            continue

        # 过滤 entity / relationship JSON
        if any(k in obj for k in ["entity", "src_id", "tgt_id", "source_id", "target_id"]):
            continue

        text = ""
        for key in ["content", "text", "chunk", "source", "description"]:
            if key in obj and obj[key]:
                text = str(obj[key]).strip()
                break

        if len(text) < 30:
            continue

        para_id = extract_tag(text, "PARA_ID")
        section = extract_tag(text, "SECTION")
        role = extract_tag(text, "ROLE")

        cleaned_text = remove_qasper_tags(text)

        chunks.append({
            "rank": idx + 1,
            "para_id": para_id,
            "section": section,
            "role": role,
            "text": cleaned_text,
            "raw": text,
            "source_type": "json_source_line",
        })

    return chunks[:max_chunks]


def parse_plain_source_chunks(source_context: str, max_chunks: int = 20) -> List[Dict[str, Any]]:
    """
    普通文本 source chunks 解析。
    """
    if not source_context:
        return []

    parts = re.split(r"\n\s*\n|-----+|```", source_context)

    chunks = []

    for idx, part in enumerate(parts):
        part = part.strip()
        if len(part) < 30:
            continue

        if is_kg_noise(part):
            continue

        para_id = extract_tag(part, "PARA_ID")
        section = extract_tag(part, "SECTION")
        role = extract_tag(part, "ROLE")

        text = remove_qasper_tags(part)

        if len(text) < 30:
            continue

        chunks.append({
            "rank": idx + 1,
            "para_id": para_id,
            "section": section,
            "role": role,
            "text": text,
            "raw": part,
            "source_type": "plain_source_chunk",
        })

    return chunks[:max_chunks]


def parse_retrieved_context(context: str, max_chunks: int = 20) -> List[Dict[str, Any]]:
    """
    总入口：把 LightRAG 返回的 context 解析成更接近 QASPER evidence 的文本块。

    解析优先级：
    1. 带 [PARA_ID] 的段落块；
    2. source/chunk 区域里的 JSON source lines；
    3. source/chunk 区域里的普通文本块；
    4. 如果没有 source 区域，则返回空列表，不把 entity/relationship 当 evidence。
    """
    if not context:
        return []

    context = str(context).strip()

    # 1. 优先解析 PARA_ID blocks
    para_chunks = parse_para_id_blocks(context, max_chunks=max_chunks)
    if para_chunks:
        return para_chunks[:max_chunks]

    # 2. 提取 source region
    source_context = extract_source_region(context)
    if not source_context:
        return []

    # 3. source region 里可能也有 PARA_ID
    para_chunks = parse_para_id_blocks(source_context, max_chunks=max_chunks)
    if para_chunks:
        return para_chunks[:max_chunks]

    # 4. JSON source lines
    json_chunks = parse_json_source_lines(source_context, max_chunks=max_chunks)
    if json_chunks:
        return json_chunks[:max_chunks]

    # 5. plain chunks
    plain_chunks = parse_plain_source_chunks(source_context, max_chunks=max_chunks)
    return plain_chunks[:max_chunks]


def filter_chunks_by_paper(
    chunks: List[Dict[str, Any]],
    paper_id: str,
) -> List[Dict[str, Any]]:
    """
    只保留属于当前 QASPER paper_id 的 evidence chunks。
    避免跨论文污染。
    """
    if not paper_id:
        return chunks

    filtered = []

    for c in chunks:
        para_id = c.get("para_id", "")

        if para_id.startswith(paper_id + "::"):
            filtered.append(c)

    return filtered


def simple_tokenize(text: str) -> List[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return [t for t in text.split() if len(t) > 1]


def lexical_score(question: str, text: str) -> float:
    q_tokens = set(simple_tokenize(question))
    t_tokens = set(simple_tokenize(text))

    if not q_tokens or not t_tokens:
        return 0.0

    return len(q_tokens & t_tokens) / len(q_tokens)


def load_paper_paragraphs(paper_id: str) -> List[Dict[str, Any]]:
    """
    从 data/qasper_lightrag/documents/{paper_id}.txt 读取当前论文段落。
    如果 LightRAG 检索没有返回同论文 evidence，就用这个做 fallback。
    """
    doc_path = ROOT / "data" / "qasper_lightrag" / "documents" / f"{paper_id}.txt"

    if not doc_path.exists():
        return []

    with open(doc_path, "r", encoding="utf-8") as f:
        text = f.read()

    parts = re.split(r"(?=\[PARA_ID=)", text)

    paragraphs = []

    for idx, part in enumerate(parts):
        part = part.strip()
        if len(part) < 30:
            continue

        para_id = extract_tag(part, "PARA_ID")
        section = extract_tag(part, "SECTION")
        role = extract_tag(part, "ROLE")
        body = remove_qasper_tags(part)

        if len(body) < 30:
            continue

        paragraphs.append({
            "rank": idx + 1,
            "para_id": para_id,
            "section": section,
            "role": role,
            "text": body,
            "raw": part,
            "source_type": "paper_lexical_fallback",
        })

    return paragraphs


def fallback_retrieve_from_same_paper(
    question: str,
    paper_id: str,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """
    当 LightRAG 没有返回当前论文的证据时，
    在当前论文内部用简单词重合检索 top-k 段落。
    """
    paragraphs = load_paper_paragraphs(paper_id)

    scored = []

    for p in paragraphs:
        score = lexical_score(question, p.get("text", ""))
        p = dict(p)
        p["fallback_score"] = score
        scored.append(p)

    scored.sort(key=lambda x: x["fallback_score"], reverse=True)

    return [x for x in scored if x.get("fallback_score", 0.0) > 0][:top_k]
def format_retrieved_evidence(chunks: List[Dict[str, Any]]) -> List[str]:
    return [c.get("text", "").strip() for c in chunks if c.get("text", "").strip()]
def build_concise_answer_prompt(
    question: str,
    retrieved_evidence: List[str],
    is_yes_no: bool = False,
    max_evidence_chars: int = 6000,
) -> str:
    """
    构造 QASPER 风格的简短回答 prompt。
    目标：提高 Answer-F1，避免模型输出长篇解释。
    """
    evidence_texts = []
    total_chars = 0

    for idx, ev in enumerate(retrieved_evidence, start=1):
        ev = str(ev).strip()
        if not ev:
            continue

        if total_chars + len(ev) > max_evidence_chars:
            break

        evidence_texts.append(f"[Evidence {idx}]\n{ev}")
        total_chars += len(ev)

    evidence_block = "\n\n".join(evidence_texts)

    if is_yes_no:
        answer_rule = (
            "If the question is a yes/no question, start with 'Yes' or 'No', "
            "then give a very short explanation."
        )
    else:
        answer_rule = (
            "Answer in one concise sentence. "
            "Use no more than 35 words unless the question asks for results or comparisons."
        )

    prompt = f"""
You are answering a question about a scientific paper.

Use ONLY the evidence provided below.
Do not use outside knowledge.
Do not include references, citations, bullet points, markdown, or background explanations.
Do not say "Based on the context" or "The context states".

{answer_rule}

If the evidence is insufficient, answer exactly:
Unanswerable.

Question:
{question}

Evidence:
{evidence_block}

Answer:
""".strip()

    return prompt


async def query_answer_concise(
    question: str,
    retrieved_evidence: List[str],
    is_yes_no: bool = False,
) -> str:
    """
    用 retrieved_evidence 生成简短答案。
    这个函数用于替代 LightRAG 默认的长答案生成。
    """
    if not retrieved_evidence:
        return "Unanswerable."

    prompt = build_concise_answer_prompt(
        question=question,
        retrieved_evidence=retrieved_evidence,
        is_yes_no=is_yes_no,
    )

    answer = await deepseek_complete(
        prompt=prompt,
        system_prompt=(
            "You are a concise scientific question-answering assistant. "
            "You must answer briefly and only from the provided evidence."
        ),
        temperature=0.0,
        max_tokens=128,
    )

    answer = str(answer).strip()

    # 再做一次简单清理，防止模型还是输出多余格式
    bad_prefixes = [
        "Based on the context,",
        "Based on the provided context,",
        "According to the evidence,",
        "According to the provided evidence,",
    ]

    for prefix in bad_prefixes:
        if answer.lower().startswith(prefix.lower()):
            answer = answer[len(prefix):].strip()

    return answer


# ============================================================
# 5. Main
# ============================================================

async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
    "--concise_answer",
    action="store_true",
    help="Generate concise evidence-constrained answers to improve QASPER Answer-F1.",
)
    parser.add_argument(
        "--modes",
        type=str,
        default=",".join(QUERY_MODES),
        help="Comma-separated query modes, e.g. naive,local,global,hybrid",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Limit number of questions for debugging. 0 means all.",
    )
    parser.add_argument(
        "--max_chunks",
        type=int,
        default=20,
        help="Maximum retrieved evidence chunks to save.",
    )
    args = parser.parse_args()

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    ANSWER_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("LightRAG QASPER Answer Generation With Context")
    print(f"LLM provider : DeepSeek")
    print(f"DeepSeek model: {DEEPSEEK_MODEL}")
    print(f"Storage dir  : {STORAGE_DIR}")
    print(f"Answer dir   : {ANSWER_DIR}")
    print(f"Modes        : {modes}")
    print(f"Limit        : {args.limit if args.limit else 'all'}")
    print("=" * 80)

    questions = load_questions(limit=args.limit)
    print(f"Loaded questions: {len(questions)}")

    rag = await build_rag()

    for mode in modes:
        output_mode = f"{mode}_concise" if args.concise_answer else mode
        output_file = ANSWER_DIR / f"qasper_{output_mode}.jsonl"

        print(f"\nRunning mode: {mode}")
        print(f"Output: {output_file}")

        success_count = 0
        error_count = 0
        no_context_count = 0
        no_evidence_count = 0

        with open(output_file, "w", encoding="utf-8") as fout:
            for item in tqdm(questions, desc=f"Querying {mode}"):
                try:
                    question = item["question"]

                    retrieved_context, context_error = await query_context(
                        rag=rag,
                        question=question,
                        mode=mode,
                    )

                    retrieved_chunks = parse_retrieved_context(
                        retrieved_context,
                        max_chunks=args.max_chunks,
                    )

                    retrieved_evidence = format_retrieved_evidence(retrieved_chunks)

                    if args.concise_answer:
                        prediction = await query_answer_concise(
                            question=question,
                            retrieved_evidence=retrieved_evidence,
                            is_yes_no=item.get("is_yes_no", False),
                        )
                    else:
                        prediction = await query_answer(
                            rag=rag,
                            question=question,
                            mode=mode,
                        )

                    if (
                        not retrieved_context
                        or context_error
                        or "[no-context]" in prediction.lower()
                        or "[context_error]" in retrieved_context.lower()
                    ):
                        no_context_count += 1

                    if not retrieved_evidence:
                        no_evidence_count += 1

                    record = {
                        "id": item.get("id", ""),
                        "paper_id": item.get("paper_id", ""),
                        "question": item.get("question", ""),

                        "gold_answers": item.get("gold_answers", []),
                        "gold_evidence": item.get("gold_evidence", []),
                        "answer_types": item.get("answer_types", []),
                        "is_unanswerable": item.get("is_unanswerable", False),
                        "is_yes_no": item.get("is_yes_no", False),
                        "yes_no_value": item.get("yes_no_value", None),

                        "prediction": prediction,

                        "retrieved_context": retrieved_context,
                        "retrieved_evidence": retrieved_evidence,

                        "retrieved_chunks": retrieved_chunks,
                        "retrieved_para_ids": [c.get("para_id", "") for c in retrieved_chunks],
                        "retrieved_sections": [c.get("section", "") for c in retrieved_chunks],
                        "retrieved_roles": [c.get("role", "") for c in retrieved_chunks],
                        "retrieved_source_types": [c.get("source_type", "") for c in retrieved_chunks],

                        "mode": output_mode,
                        "base_mode": mode,
                        "answer_style": "concise" if args.concise_answer else "default",
                        "llm": DEEPSEEK_MODEL,
                        "context_error": context_error,
                        "error": "",
                    }

                    success_count += 1

                except Exception as e:
                    record = {
                        "id": item.get("id", ""),
                        "paper_id": item.get("paper_id", ""),
                        "question": item.get("question", ""),

                        "gold_answers": item.get("gold_answers", []),
                        "gold_evidence": item.get("gold_evidence", []),
                        "answer_types": item.get("answer_types", []),
                        "is_unanswerable": item.get("is_unanswerable", False),
                        "is_yes_no": item.get("is_yes_no", False),
                        "yes_no_value": item.get("yes_no_value", None),

                        "prediction": "",
                        "retrieved_context": "",
                        "retrieved_evidence": [],
                        "retrieved_chunks": [],
                        "retrieved_para_ids": [],
                        "retrieved_sections": [],
                        "retrieved_roles": [],
                        "retrieved_source_types": [],

                        "mode": mode,
                        "llm": DEEPSEEK_MODEL,
                        "context_error": "",
                        "error": str(e),
                    }
                    error_count += 1

                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                fout.flush()

        print(f"Finished mode: {mode}")
        print(f"Success     : {success_count}")
        print(f"Error       : {error_count}")
        print(f"No context  : {no_context_count}")
        print(f"No evidence : {no_evidence_count}")

    print("\nAll answers generated.")


if __name__ == "__main__":
    asyncio.run(main())