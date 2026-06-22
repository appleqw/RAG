import json
import shutil
from pathlib import Path
from typing import Any, Dict, List
from tqdm import tqdm


ROOT_DIR = Path(__file__).resolve().parents[1]

RAW_QASPER_DIR = ROOT_DIR / "data" / "qasper"

OUTPUT_DIR = ROOT_DIR / "data" / "qasper_lightrag"
DOCUMENT_DIR = OUTPUT_DIR / "documents"
QUESTION_DIR = OUTPUT_DIR / "questions"
META_DIR = OUTPUT_DIR / "meta"

MAX_TRAIN_PAPERS = 60
MAX_VALIDATION_PAPERS = 20
MAX_TEST_PAPERS = 20
MAX_QUESTIONS = 300

MIN_EVIDENCE_CHARS = 20


# ============================================================
# 1. 基础工具
# ============================================================

def ensure_dirs() -> None:
    DOCUMENT_DIR.mkdir(parents=True, exist_ok=True)
    QUESTION_DIR.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)


def reset_output_dirs() -> None:
    """
    每次重新准备数据时，清理旧的 documents/questions/meta。
    防止旧文件残留影响后续建索引和评价。
    """
    for folder in [DOCUMENT_DIR, QUESTION_DIR, META_DIR]:
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True, exist_ok=True)


def normalize_text(x: Any) -> str:
    """
    保守型文本标准化：
    - 不转小写；
    - 不删除标点；
    - 只去掉首尾空格，并把 list/dict 转成可读文本。
    这样可以尽量保留论文原文、公式、表格描述。
    """
    if x is None:
        return ""

    if isinstance(x, str):
        return x.strip()

    if isinstance(x, list):
        parts = []
        for item in x:
            text = normalize_text(item)
            if text:
                parts.append(text)
        return " ".join(parts).strip()

    if isinstance(x, dict):
        parts = []
        for value in x.values():
            text = normalize_text(value)
            if text:
                parts.append(text)
        return " ".join(parts).strip()

    return str(x).strip()


def dedup_list(items: List[Any], min_chars: int = 0) -> List[str]:
    """
    去重 + 过滤过短文本。
    gold_evidence 建议 min_chars=20，避免 "It is a" 这种碎片进入标准证据。
    """
    out = []
    seen = set()

    for x in items:
        text = normalize_text(x)
        if not text:
            continue

        if len(text) < min_chars:
            continue

        if text not in seen:
            seen.add(text)
            out.append(text)

    return out


def extract_text_list(x: Any) -> List[str]:
    """
    把 evidence / spans / figures 等各种格式统一转换成文本列表。
    """
    if x is None:
        return []

    if isinstance(x, str):
        text = x.strip()
        return [text] if text else []

    if isinstance(x, list):
        out = []
        for item in x:
            out.extend(extract_text_list(item))
        return out

    if isinstance(x, dict):
        # 对 evidence / float / table 这类 dict，优先取常见文本字段
        preferred_keys = [
            "text",
            "content",
            "evidence",
            "paragraph",
            "caption",
            "figure_caption",
            "table_caption",
            "name",
            "title",
        ]

        for key in preferred_keys:
            if key in x:
                values = extract_text_list(x[key])
                if values:
                    return values

        text = normalize_text(x)
        return [text] if text else []

    text = normalize_text(x)
    return [text] if text else []


def get_paper_id(json_path: Path, item: Dict[str, Any]) -> str:
    return (
        item.get("id")
        or item.get("paper_id")
        or item.get("paperId")
        or json_path.stem
    )


# ============================================================
# 2. 论文结构标签：SECTION / ROLE / PARA_ID
# ============================================================

def infer_section_role(section_name: str) -> str:
    """
    根据论文 section 名称推断结构角色。
    用于后续 QASPER-aware section-guided reranking。
    """
    name = normalize_text(section_name).lower()

    if "abstract" in name:
        return "abstract"

    if any(k in name for k in ["introduction", "motivation"]):
        return "introduction"

    if any(k in name for k in ["related work", "background", "preliminar"]):
        return "background"

    if any(k in name for k in ["method", "approach", "model", "architecture", "framework"]):
        return "method"

    if any(k in name for k in ["dataset", "data set", "data", "corpus", "benchmark"]):
        return "dataset"

    if any(k in name for k in ["experiment", "experimental", "setup", "implementation", "training"]):
        return "experiment"

    if any(k in name for k in ["result", "evaluation", "analysis", "performance"]):
        return "result"

    if any(k in name for k in ["discussion", "limitation", "error analysis"]):
        return "discussion"

    if any(k in name for k in ["conclusion", "future work"]):
        return "conclusion"

    if any(k in name for k in ["table", "figure", "appendix", "supplement"]):
        return "appendix"

    return "other"


def make_paragraph_block(
    paper_id: str,
    para_id: str,
    section: str,
    role: str,
    text: str,
) -> str:
    text = normalize_text(text)
    if not text:
        return ""

    return (
        f"[PARA_ID={paper_id}::{para_id}]\n"
        f"[SECTION={section}]\n"
        f"[ROLE={role}]\n"
        f"{text}\n"
    )


def add_figures_and_tables(item: Dict[str, Any], paper_id: str) -> List[str]:
    """
    QASPER 中部分 evidence 可能来自 figure/table。
    这里把 figures_and_tables 也加入文档，避免表格类问题完全检索不到。
    """
    blocks = []
    floats = item.get("figures_and_tables", [])

    if not floats:
        return blocks

    if isinstance(floats, dict):
        # 有些版本可能是 dict of lists
        iterable = []
        for key, value in floats.items():
            if isinstance(value, list):
                for sub_idx, sub_value in enumerate(value):
                    iterable.append((f"{key}_{sub_idx}", sub_value))
            else:
                iterable.append((str(key), value))
    elif isinstance(floats, list):
        iterable = [(str(i), value) for i, value in enumerate(floats)]
    else:
        iterable = [("0", floats)]

    for idx, float_obj in iterable:
        text = normalize_text(float_obj)
        if not text:
            continue

        blocks.append(
            make_paragraph_block(
                paper_id=paper_id,
                para_id=f"FLOAT::{idx}",
                section="Figures and Tables",
                role="appendix",
                text=f"FLOAT SELECTED: {text}",
            )
        )

    return blocks


def paper_to_text(item: Dict[str, Any], paper_id: str = "") -> str:
    """
    QASPER 论文 JSON 转成带结构标签的 txt。

    重点：
    1. 保留 title / abstract / section / paragraph；
    2. 给每段加 PARA_ID；
    3. 给每段加 SECTION 和 ROLE；
    4. 加入 figures_and_tables，方便表格/图类问题检索。
    """
    title = normalize_text(item.get("title", ""))
    abstract = normalize_text(item.get("abstract", ""))
    full_text = item.get("full_text", {})

    parts = []

    if title:
        parts.append(
            make_paragraph_block(
                paper_id=paper_id,
                para_id="TITLE",
                section="Title",
                role="title",
                text=title,
            )
        )

    if abstract:
        parts.append(
            make_paragraph_block(
                paper_id=paper_id,
                para_id="ABSTRACT",
                section="Abstract",
                role="abstract",
                text=abstract,
            )
        )

    if isinstance(full_text, dict):
        section_names = full_text.get("section_name", [])
        paragraphs_list = full_text.get("paragraphs", [])

        for s_idx, (sec_name, paragraphs) in enumerate(zip(section_names, paragraphs_list)):
            sec_name = normalize_text(sec_name) or "Section"
            role = infer_section_role(sec_name)

            if isinstance(paragraphs, list):
                for p_idx, paragraph in enumerate(paragraphs):
                    text = normalize_text(paragraph)
                    if not text:
                        continue

                    parts.append(
                        make_paragraph_block(
                            paper_id=paper_id,
                            para_id=f"S{s_idx}::P{p_idx}",
                            section=sec_name,
                            role=role,
                            text=text,
                        )
                    )
            else:
                text = normalize_text(paragraphs)
                if text:
                    parts.append(
                        make_paragraph_block(
                            paper_id=paper_id,
                            para_id=f"S{s_idx}::P0",
                            section=sec_name,
                            role=role,
                            text=text,
                        )
                    )

    elif isinstance(full_text, list):
        for s_idx, section in enumerate(full_text):
            if isinstance(section, dict):
                sec_name = (
                    section.get("section_name")
                    or section.get("section")
                    or section.get("heading")
                    or "Section"
                )
                sec_name = normalize_text(sec_name)
                role = infer_section_role(sec_name)

                paragraphs = (
                    section.get("paragraphs")
                    or section.get("text")
                    or section.get("content")
                    or []
                )

                if isinstance(paragraphs, list):
                    for p_idx, paragraph in enumerate(paragraphs):
                        text = normalize_text(paragraph)
                        if not text:
                            continue

                        parts.append(
                            make_paragraph_block(
                                paper_id=paper_id,
                                para_id=f"S{s_idx}::P{p_idx}",
                                section=sec_name,
                                role=role,
                                text=text,
                            )
                        )
                else:
                    text = normalize_text(paragraphs)
                    if text:
                        parts.append(
                            make_paragraph_block(
                                paper_id=paper_id,
                                para_id=f"S{s_idx}::P0",
                                section=sec_name,
                                role=role,
                                text=text,
                            )
                        )
            else:
                text = normalize_text(section)
                if text:
                    parts.append(
                        make_paragraph_block(
                            paper_id=paper_id,
                            para_id=f"S{s_idx}::P0",
                            section="Section",
                            role="other",
                            text=text,
                        )
                    )

    # 加入图表内容
    parts.extend(add_figures_and_tables(item, paper_id))

    return "\n\n".join(p for p in parts if p.strip()).strip()


# ============================================================
# 3. QASPER answer / evidence 解析
# ============================================================

def merge_answer_result(base: Dict[str, Any], other: Dict[str, Any]) -> None:
    base["gold_answers"].extend(other.get("gold_answers", []))
    base["gold_evidence"].extend(other.get("gold_evidence", []))
    base["answer_types"].extend(other.get("answer_types", []))

    base["is_unanswerable"] = base["is_unanswerable"] or other.get("is_unanswerable", False)
    base["is_yes_no"] = base["is_yes_no"] or other.get("is_yes_no", False)

    if base["yes_no_value"] is None:
        base["yes_no_value"] = other.get("yes_no_value", None)

    base["gold_answers"] = dedup_list(base["gold_answers"], min_chars=1)
    base["gold_evidence"] = dedup_list(base["gold_evidence"], min_chars=MIN_EVIDENCE_CHARS)
    base["answer_types"] = dedup_list(base["answer_types"], min_chars=1)


def extract_answer_fields(answer_obj: Any) -> Dict[str, Any]:
    """
    兼容 QASPER 多种 answers 嵌套格式：

    1. answer_obj 是 list；
    2. answer_obj 是 {"answer": dict}；
    3. answer_obj 是 {"answer": list}；
    4. answer_obj 直接包含 free_form_answer / extractive_spans / evidence。
    """
    result = {
        "gold_answers": [],
        "gold_evidence": [],
        "answer_types": [],
        "is_unanswerable": False,
        "is_yes_no": False,
        "yes_no_value": None,
    }

    if answer_obj is None:
        return result

    # list：递归处理
    if isinstance(answer_obj, list):
        for sub in answer_obj:
            sub_result = extract_answer_fields(sub)
            merge_answer_result(result, sub_result)
        return result

    # str：当成 free-form answer
    if isinstance(answer_obj, str):
        text = answer_obj.strip()
        if text:
            result["gold_answers"].append(text)
            result["answer_types"].append("free_form")
        return result

    # 非 dict：转成文本
    if not isinstance(answer_obj, dict):
        text = normalize_text(answer_obj)
        if text:
            result["gold_answers"].append(text)
            result["answer_types"].append("free_form")
        return result

    # QASPER 常见结构：{"answer": ...}
    # 其中 answer_obj["answer"] 可能是 dict，也可能是 list
    if "answer" in answer_obj:
        inner = answer_obj.get("answer")
        inner_result = extract_answer_fields(inner)
        merge_answer_result(result, inner_result)

        # 有些版本把 evidence 放在外层
        outer_evidence = answer_obj.get("evidence", [])
        if outer_evidence:
            result["gold_evidence"].extend(extract_text_list(outer_evidence))

        highlighted = answer_obj.get("highlighted_evidence", [])
        if highlighted:
            result["gold_evidence"].extend(extract_text_list(highlighted))

        result["gold_answers"] = dedup_list(result["gold_answers"], min_chars=1)
        result["gold_evidence"] = dedup_list(result["gold_evidence"], min_chars=MIN_EVIDENCE_CHARS)
        result["answer_types"] = dedup_list(result["answer_types"], min_chars=1)

        return result

    # 直接是 answer dict
    free_form = normalize_text(answer_obj.get("free_form_answer", ""))
    if free_form:
        result["gold_answers"].append(free_form)
        result["answer_types"].append("free_form")

    extractive_spans = answer_obj.get("extractive_spans", [])
    spans = extract_text_list(extractive_spans)
    if spans:
        result["gold_answers"].extend(spans)
        result["answer_types"].append("extractive")

    yes_no = answer_obj.get("yes_no", None)
    if yes_no is not None:
        result["is_yes_no"] = True

        if isinstance(yes_no, bool):
            result["yes_no_value"] = yes_no
            result["gold_answers"].append("yes" if yes_no else "no")
        else:
            yes_no_text = str(yes_no).lower().strip()
            if yes_no_text in ["yes", "true", "1"]:
                result["yes_no_value"] = True
                result["gold_answers"].append("yes")
            elif yes_no_text in ["no", "false", "0"]:
                result["yes_no_value"] = False
                result["gold_answers"].append("no")

        result["answer_types"].append("yes_no")

    unanswerable = answer_obj.get("unanswerable", False)
    if unanswerable is True:
        result["is_unanswerable"] = True
        result["gold_answers"].append("Unanswerable")
        result["answer_types"].append("unanswerable")

    evidence = answer_obj.get("evidence", [])
    if evidence:
        result["gold_evidence"].extend(extract_text_list(evidence))

    highlighted = answer_obj.get("highlighted_evidence", [])
    if highlighted:
        result["gold_evidence"].extend(extract_text_list(highlighted))

    result["gold_answers"] = dedup_list(result["gold_answers"], min_chars=1)
    result["gold_evidence"] = dedup_list(result["gold_evidence"], min_chars=MIN_EVIDENCE_CHARS)
    result["answer_types"] = dedup_list(result["answer_types"], min_chars=1)

    return result


def extract_questions(item: Dict[str, Any], paper_id: str) -> List[Dict[str, Any]]:
    """
    兼容两种 QASPER 格式：
    1. qas 是 list；
    2. qas 是 dict，里面包含 question / question_id / answers。
    """
    qas = item.get("qas", [])
    results = []

    # 情况一：qas 是 list
    if isinstance(qas, list):
        for idx, qa in enumerate(qas):
            if not isinstance(qa, dict):
                continue

            question = normalize_text(qa.get("question", ""))
            if not question:
                continue

            qid = qa.get("question_id", str(idx))
            answers = qa.get("answers", [])

            merged = {
                "gold_answers": [],
                "gold_evidence": [],
                "answer_types": [],
                "is_unanswerable": False,
                "is_yes_no": False,
                "yes_no_value": None,
            }

            extracted = extract_answer_fields(answers)
            merge_answer_result(merged, extracted)

            results.append({
                "id": f"{paper_id}_{qid}",
                "paper_id": paper_id,
                "question": question,
                "gold_answers": dedup_list(merged["gold_answers"], min_chars=1),
                "gold_evidence": dedup_list(merged["gold_evidence"], min_chars=MIN_EVIDENCE_CHARS),
                "answer_types": dedup_list(merged["answer_types"], min_chars=1),
                "is_unanswerable": merged["is_unanswerable"],
                "is_yes_no": merged["is_yes_no"],
                "yes_no_value": merged["yes_no_value"],
            })

        return results

    # 情况二：qas 是 dict
    if isinstance(qas, dict):
        questions = qas.get("question", [])
        question_ids = qas.get("question_id", [])
        answers_list = qas.get("answers", [])

        for idx, question in enumerate(questions):
            question = normalize_text(question)
            if not question:
                continue

            qid = question_ids[idx] if idx < len(question_ids) else str(idx)
            answers = answers_list[idx] if idx < len(answers_list) else []

            merged = {
                "gold_answers": [],
                "gold_evidence": [],
                "answer_types": [],
                "is_unanswerable": False,
                "is_yes_no": False,
                "yes_no_value": None,
            }

            extracted = extract_answer_fields(answers)
            merge_answer_result(merged, extracted)

            results.append({
                "id": f"{paper_id}_{qid}",
                "paper_id": paper_id,
                "question": question,
                "gold_answers": dedup_list(merged["gold_answers"], min_chars=1),
                "gold_evidence": dedup_list(merged["gold_evidence"], min_chars=MIN_EVIDENCE_CHARS),
                "answer_types": dedup_list(merged["answer_types"], min_chars=1),
                "is_unanswerable": merged["is_unanswerable"],
                "is_yes_no": merged["is_yes_no"],
                "yes_no_value": merged["yes_no_value"],
            })

        return results

    print(f"[WARN] unsupported qas format in paper {paper_id}: {type(qas)}")
    return results


# ============================================================
# 4. 处理 split
# ============================================================

def process_split(split_name: str, max_papers: int) -> List[Dict[str, Any]]:
    split_dir = RAW_QASPER_DIR / split_name

    if not split_dir.exists():
        print(f"[WARN] split dir not found: {split_dir}")
        return []

    json_files = sorted(split_dir.glob("*.json"))

    print(f"\nProcessing split: {split_name}")
    print(f"Found json files: {len(json_files)}")

    all_questions = []
    paper_count = 0

    for json_path in tqdm(json_files[:max_papers], desc=f"Preparing {split_name}"):
        with open(json_path, "r", encoding="utf-8") as f:
            item = json.load(f)

        raw_paper_id = get_paper_id(json_path, item)
        paper_id = f"{split_name}_{raw_paper_id}"

        text = paper_to_text(item, paper_id=paper_id)

        if len(text) < 500:
            print(f"[SKIP] too short: {json_path.name}")
            continue

        doc_path = DOCUMENT_DIR / f"{paper_id}.txt"

        with open(doc_path, "w", encoding="utf-8") as f:
            f.write(text)

        meta = {
            "paper_id": paper_id,
            "split": split_name,
            "title": normalize_text(item.get("title", "")),
            "source_json": str(json_path),
            "document_path": str(doc_path),
        }

        with open(META_DIR / f"{paper_id}.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        questions = extract_questions(item, paper_id)
        all_questions.extend(questions)
        paper_count += 1

    print(f"Saved papers from {split_name}: {paper_count}")
    print(f"Extracted questions from {split_name}: {len(all_questions)}")

    return all_questions


# ============================================================
# 5. 主流程
# ============================================================

def print_question_stats(questions: List[Dict[str, Any]]) -> None:
    total = len(questions)

    if total == 0:
        print("No questions extracted.")
        return

    gold_answers_empty = sum(1 for q in questions if not q.get("gold_answers"))
    gold_evidence_empty = sum(1 for q in questions if not q.get("gold_evidence"))
    yes_no_count = sum(1 for q in questions if q.get("is_yes_no"))
    unanswerable_count = sum(1 for q in questions if q.get("is_unanswerable"))

    print("\nQuestion statistics:")
    print(f"Total questions      : {total}")
    print(f"Gold answers empty   : {gold_answers_empty}/{total}")
    print(f"Gold evidence empty  : {gold_evidence_empty}/{total}")
    print(f"Yes/No questions     : {yes_no_count}")
    print(f"Unanswerable questions: {unanswerable_count}")

    print("\nFirst question example:")
    print(json.dumps(questions[0], ensure_ascii=False, indent=2)[:3000])


def main() -> None:
    reset_output_dirs()

    train_questions = process_split("train", MAX_TRAIN_PAPERS)
    validation_questions = process_split("validation", MAX_VALIDATION_PAPERS)
    test_questions = process_split("test", MAX_TEST_PAPERS)

    all_questions = train_questions + validation_questions + test_questions
    all_questions = all_questions[:MAX_QUESTIONS]

    output_question_file = QUESTION_DIR / "qasper_questions.jsonl"

    with open(output_question_file, "w", encoding="utf-8") as f:
        for q in all_questions:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    print("\nDone.")
    print(f"Documents saved to : {DOCUMENT_DIR}")
    print(f"Questions saved to : {output_question_file}")
    print(f"Total questions    : {len(all_questions)}")

    print_question_stats(all_questions)


if __name__ == "__main__":
    main()