import sys
import re
import json
import argparse
import asyncio
from pathlib import Path
from typing import Any, Dict, List, Tuple
from collections import Counter

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lightrag import LightRAG, QueryParam
from lightrag.utils import EmbeddingFunc

from experiments.config import (
    QUESTION_DIR,
    DOCUMENT_DIR,
    STORAGE_DIR,
    ANSWER_DIR,
    EMBEDDING_DIM,
)

from experiments.deepseek_client import deepseek_complete, DEEPSEEK_MODEL
from experiments.local_embedding import local_embedding_func


# ============================================================
# 0. Ablation configuration
# ============================================================

ABLATION_CHOICES = [
    "full",
    "no_graph",
    "no_paper",
    "no_section",
    "no_rerank",
    "no_concise",
]


def get_ablation_config(ablation: str) -> Dict[str, bool]:
    """
    控制 Graph-Guided QASPER-LightRAG 的消融实验。

    full:
        完整方法。
    no_graph:
        去掉 LightRAG 图实体引导，只保留问题-段落 lexical/phrase 检索。
    no_paper:
        去掉 paper_id 同论文过滤，允许 LightRAG 原始检索结果跨论文进入候选池。
    no_section:
        去掉章节角色感知权重，Ss(q,p) 固定为 1。
    no_rerank:
        去掉融合重排序函数，直接使用候选池的原始顺序 Top-k。
    no_concise:
        去掉简短证据约束生成，答案直接使用原始 LightRAG 生成结果。
    """
    config = {
        "use_graph": True,
        "use_paper_constraint": True,
        "use_section": True,
        "use_rerank": True,
        "use_concise": True,
    }

    if ablation == "full":
        return config

    if ablation == "no_graph":
        config["use_graph"] = False
    elif ablation == "no_paper":
        config["use_paper_constraint"] = False
    elif ablation == "no_section":
        config["use_section"] = False
    elif ablation == "no_rerank":
        config["use_rerank"] = False
    elif ablation == "no_concise":
        config["use_concise"] = False
    else:
        raise ValueError(f"Unknown ablation: {ablation}")

    return config


# ============================================================
# 1. Basic text utils
# ============================================================

def normalize_for_match(text: Any) -> str:
    if text is None:
        return ""
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s\-]", " ", text)
    text = " ".join(text.split())
    return text


def simple_tokenize(text: Any) -> List[str]:
    text = normalize_for_match(text)
    return [t for t in text.split() if len(t) > 1]


def lexical_overlap_score(question: str, passage: str) -> float:
    q_tokens = simple_tokenize(question)
    p_tokens = simple_tokenize(passage)

    if not q_tokens or not p_tokens:
        return 0.0

    q_counter = Counter(q_tokens)
    p_counter = Counter(p_tokens)

    common = q_counter & p_counter
    num_same = sum(common.values())

    return num_same / max(len(q_tokens), 1)


def exact_phrase_bonus(question: str, passage: str) -> float:
    q = normalize_for_match(question)
    p = normalize_for_match(passage)

    q = re.sub(
        r"\b(what|which|who|when|where|why|how|is|are|was|were|does|do|did|the|a|an|of|in|on|for|to|with|by)\b",
        " ",
        q,
    )
    q = " ".join(q.split())

    if not q:
        return 0.0

    if q in p:
        return 1.0

    tokens = q.split()

    for n in range(min(4, len(tokens)), 1, -1):
        for i in range(len(tokens) - n + 1):
            phrase = " ".join(tokens[i:i + n])
            if phrase and phrase in p:
                return 0.6

    return 0.0


# ============================================================
# 2. QASPER question type and section weight
# ============================================================

def classify_qasper_question(question: str) -> str:
    q = normalize_for_match(question)

    if any(k in q for k in ["main contribution", "contribution", "novel", "propose", "proposed"]):
        return "contribution"

    if any(k in q for k in ["method", "approach", "model", "architecture", "framework", "algorithm"]):
        return "method"

    if any(k in q for k in ["dataset", "data set", "corpus", "benchmark", "data"]):
        return "dataset"

    if any(k in q for k in ["experiment", "experimental setup", "implementation", "hyperparameter", "training"]):
        return "experiment"

    if any(k in q for k in ["result", "performance", "outperform", "baseline", "score", "accuracy", "f1", "bleu", "rouge"]):
        return "result"

    if any(k in q for k in ["limitation", "weakness", "future work", "fail", "error"]):
        return "limitation"

    if q.startswith(("does ", "do ", "did ", "is ", "are ", "was ", "were ", "can ", "could ")):
        return "yes_no"

    if any(k in q for k in ["what is", "define", "definition", "mean"]):
        return "definition"

    if any(k in q for k in ["why", "how", "effect", "influence", "impact", "reason"]):
        return "reasoning"

    return "general"


def section_weight(qtype: str, role: str, section: str) -> float:
    role = normalize_for_match(role)
    section = normalize_for_match(section)

    weight_table = {
        "contribution": {
            "abstract": 1.25,
            "introduction": 1.25,
            "conclusion": 1.10,
            "method": 1.05,
        },
        "method": {
            "method": 1.35,
            "experiment": 1.08,
            "introduction": 1.05,
        },
        "dataset": {
            "dataset": 1.35,
            "experiment": 1.25,
            "method": 1.08,
            "appendix": 1.05,
        },
        "experiment": {
            "experiment": 1.35,
            "dataset": 1.20,
            "result": 1.12,
            "method": 1.08,
        },
        "result": {
            "result": 1.35,
            "experiment": 1.25,
            "appendix": 1.10,
            "discussion": 1.05,
        },
        "limitation": {
            "discussion": 1.35,
            "conclusion": 1.25,
            "result": 1.08,
        },
        "definition": {
            "abstract": 1.15,
            "introduction": 1.25,
            "background": 1.25,
            "method": 1.10,
        },
        "reasoning": {
            "method": 1.15,
            "result": 1.15,
            "discussion": 1.15,
            "introduction": 1.08,
        },
        "yes_no": {
            "abstract": 1.05,
            "introduction": 1.08,
            "method": 1.10,
            "experiment": 1.10,
            "result": 1.10,
        },
        "general": {
            "abstract": 1.08,
            "introduction": 1.08,
            "method": 1.08,
            "result": 1.08,
        },
    }

    table = weight_table.get(qtype, weight_table["general"])

    if role in table:
        return table[role]

    for key, value in table.items():
        if key in section:
            return value

    return 1.0


# ============================================================
# 3. QASPER paragraph tag parser
# ============================================================

def extract_tag(text: str, tag: str) -> str:
    pattern = r"\[" + re.escape(tag) + r"=([^\]]+)\]"
    match = re.search(pattern, text)
    return match.group(1).strip() if match else ""


def remove_qasper_tags(text: str) -> str:
    text = re.sub(r"\[PARA_ID=[^\]]+\]", "", text)
    text = re.sub(r"\[SECTION=[^\]]+\]", "", text)
    text = re.sub(r"\[ROLE=[^\]]+\]", "", text)
    return text.strip()


def parse_para_blocks(text: str, source_type: str) -> List[Dict[str, Any]]:
    if not text or "[PARA_ID=" not in text:
        return []

    parts = re.split(r"(?=\[PARA_ID=)", text)

    chunks = []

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

        chunks.append({
            "rank": idx + 1,
            "para_id": para_id,
            "section": section,
            "role": role,
            "text": body,
            "raw": part,
            "source_type": source_type,
        })

    return chunks


# ============================================================
# 4. LightRAG context parsing
# ============================================================

def is_kg_noise(text: str) -> bool:
    lower = text.lower().strip()

    noise_patterns = [
        "knowledge graph data (entity)",
        "knowledge graph data (entities)",
        "knowledge graph data (relationship)",
        "knowledge graph data (relationships)",
        "-----entities-----",
        "-----relationships-----",
        "entities:",
        "relationships:",
        "```json",
        "```csv",
    ]

    if any(p in lower for p in noise_patterns):
        return True

    if lower.startswith("{") and lower.endswith("}"):
        try:
            obj = json.loads(text)
            if any(k in obj for k in ["entity", "src_id", "tgt_id", "source_id", "target_id"]):
                return True
        except Exception:
            pass

    return False


def extract_source_region(context: str) -> str:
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

    for marker in source_markers:
        idx = lower_context.find(marker.lower())
        if idx != -1:
            start = idx + len(marker)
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


def parse_lightrag_source_chunks(context: str, max_chunks: int = 30) -> List[Dict[str, Any]]:
    if not context:
        return []

    context = str(context).strip()

    para_chunks = parse_para_blocks(context, source_type="lightrag_para")
    if para_chunks:
        return para_chunks[:max_chunks]

    source_region = extract_source_region(context)

    if not source_region:
        return []

    para_chunks = parse_para_blocks(source_region, source_type="lightrag_source_para")
    if para_chunks:
        return para_chunks[:max_chunks]

    parts = re.split(r"\n\s*\n|-----+|```", source_region)

    chunks = []

    for idx, part in enumerate(parts):
        part = part.strip()

        if len(part) < 30:
            continue

        if is_kg_noise(part):
            continue

        chunks.append({
            "rank": idx + 1,
            "para_id": extract_tag(part, "PARA_ID"),
            "section": extract_tag(part, "SECTION"),
            "role": extract_tag(part, "ROLE"),
            "text": remove_qasper_tags(part),
            "raw": part,
            "source_type": "lightrag_plain_source",
        })

    return chunks[:max_chunks]


# ============================================================
# 5. Graph entity extraction from LightRAG context
# ============================================================

def is_bad_entity(entity: str) -> bool:
    e = normalize_for_match(entity)

    if not e:
        return True

    if len(e) <= 2:
        return True

    if e.startswith("bibref") or e.startswith("figref") or e.startswith("tabref"):
        return True

    if re.fullmatch(r"[0-9]+", e):
        return True

    bad_terms = {
        "paper",
        "method",
        "model",
        "data",
        "dataset",
        "result",
        "results",
        "experiment",
        "experiments",
        "table",
        "figure",
    }

    if e in bad_terms:
        return True

    return False


def extract_graph_entities_from_context(context: str, max_entities: int = 30) -> List[str]:
    """
    从 LightRAG context 中抽取图实体名。
    这一步体现 LightRAG 图结构能力。
    """
    if not context:
        return []

    entities = []

    # 1. 优先解析 JSON lines: {"entity": "...", "type": "...", "description": "..."}
    for line in context.splitlines():
        line = line.strip()

        if not line.startswith("{") or not line.endswith("}"):
            continue

        try:
            obj = json.loads(line)
        except Exception:
            continue

        entity = obj.get("entity") or obj.get("entity_name") or obj.get("name")
        if entity and not is_bad_entity(entity):
            entities.append(str(entity).strip())

    # 2. 兜底：从文本中找 entity 字段
    if not entities:
        pattern = r'"entity"\s*:\s*"([^"]+)"'
        for m in re.finditer(pattern, context):
            entity = m.group(1).strip()
            if entity and not is_bad_entity(entity):
                entities.append(entity)

    # 3. 去重
    out = []
    seen = set()

    for e in entities:
        key = normalize_for_match(e)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(e)

    return out[:max_entities]


def graph_entity_score(entities: List[str], passage: str) -> float:
    """
    计算段落与 LightRAG 图实体的匹配程度。
    """
    if not entities or not passage:
        return 0.0

    p_norm = normalize_for_match(passage)
    p_tokens = set(simple_tokenize(passage))

    valid_entities = [e for e in entities if not is_bad_entity(e)]
    valid_entities = valid_entities[:20]

    if not valid_entities:
        return 0.0

    score = 0.0
    denom = min(len(valid_entities), 10)

    for entity in valid_entities:
        e_norm = normalize_for_match(entity)
        e_tokens = set(simple_tokenize(entity))

        if not e_norm or not e_tokens:
            continue

        if e_norm in p_norm:
            score += 1.0
        else:
            overlap = len(e_tokens & p_tokens) / max(len(e_tokens), 1)
            if overlap >= 0.75:
                score += 0.5

    return min(score / max(denom, 1), 1.0)


# ============================================================
# 6. Current-paper paragraph retrieval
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
            if line:
                questions.append(json.loads(line))

    if limit and limit > 0:
        questions = questions[:limit]

    return questions


def load_paper_paragraphs(paper_id: str) -> List[Dict[str, Any]]:
    doc_path = DOCUMENT_DIR / f"{paper_id}.txt"

    if not doc_path.exists():
        return []

    with open(doc_path, "r", encoding="utf-8") as f:
        text = f.read()

    return parse_para_blocks(text, source_type="same_paper_paragraph")


def filter_chunks_by_paper(chunks: List[Dict[str, Any]], paper_id: str) -> List[Dict[str, Any]]:
    if not paper_id:
        return chunks

    filtered = []

    for c in chunks:
        para_id = c.get("para_id", "")

        if para_id.startswith(paper_id + "::"):
            filtered.append(c)

    return filtered


def retrieve_same_paper_graph_guided(
    question: str,
    paper_id: str,
    graph_entities: List[str],
    top_k: int = 30,
    use_graph: bool = True,
) -> List[Dict[str, Any]]:
    """
    在当前论文内部检索候选证据。

    use_graph=True:
        使用 LightRAG 图实体 + lexical + phrase。
    use_graph=False:
        只使用 lexical + phrase，作为 no_graph 消融。
    """
    paragraphs = load_paper_paragraphs(paper_id)

    scored = []

    for p in paragraphs:
        text = p.get("text", "")

        lex = lexical_overlap_score(question, text)
        phrase = exact_phrase_bonus(question, text)
        graph = graph_entity_score(graph_entities, text) if use_graph else 0.0

        if use_graph:
            score = 0.45 * graph + 0.35 * lex + 0.20 * phrase
        else:
            # no_graph 消融：不使用 LightRAG 图实体，只保留普通文本相关性。
            score = 0.70 * lex + 0.30 * phrase

        if score <= 0:
            continue

        p = dict(p)
        p["graph_candidate_score"] = score
        p["graph_entity_score"] = graph
        p["lexical_score_initial"] = lex
        p["phrase_score_initial"] = phrase
        p["candidate_use_graph"] = use_graph

        scored.append(p)

    scored.sort(key=lambda x: x.get("graph_candidate_score", 0.0), reverse=True)

    return scored[:top_k]

def dedup_chunks(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out = []

    for c in chunks:
        para_id = c.get("para_id", "")
        text = c.get("text", "")

        key = para_id if para_id else normalize_for_match(text)[:300]

        if not key or key in seen:
            continue

        seen.add(key)
        out.append(c)

    return out


# ============================================================
# 7. QASPER-aware graph-guided reranking
# ============================================================

def rerank_graph_guided_evidence(
    question: str,
    paper_id: str,
    graph_entities: List[str],
    lightrag_chunks: List[Dict[str, Any]],
    paper_candidates: List[Dict[str, Any]],
    top_k: int = 5,
    use_graph_score: bool = True,
    use_section_score: bool = True,
    use_rerank: bool = True,
) -> List[Dict[str, Any]]:
    """
    QASPER-aware graph-guided reranking.

    use_graph_score=False:
        图实体分数 Sg(q,p) 固定为 0，用于 no_graph 消融。
    use_section_score=False:
        章节角色分数 Ss(q,p) 固定为 1，用于 no_section 消融。
    use_rerank=False:
        不使用融合重排序函数，直接返回候选池原始顺序 Top-k，用于 no_rerank 消融。
    """
    qtype = classify_qasper_question(question)

    pool = []

    for c in lightrag_chunks:
        c = dict(c)
        c["from_lightrag"] = True
        c["from_graph_guided_paper"] = False
        pool.append(c)

    for c in paper_candidates:
        c = dict(c)
        c["from_lightrag"] = False
        c["from_graph_guided_paper"] = True
        pool.append(c)

    pool = dedup_chunks(pool)

    # no_rerank 消融：不使用本文融合打分，只使用候选池原始顺序。
    if not use_rerank:
        out = []
        for idx, c in enumerate(pool[:top_k]):
            c = dict(c)
            text = c.get("text", "")
            role = c.get("role", "")
            section = c.get("section", "")
            c["qasper_question_type"] = qtype
            c["rerank_score"] = 1.0 / max(idx + 1, 1)
            c["rank_score"] = 1.0 / max(c.get("rank", idx + 1), 1)
            c["lexical_score"] = lexical_overlap_score(question, text)
            c["phrase_score"] = exact_phrase_bonus(question, text)
            c["graph_score"] = graph_entity_score(graph_entities, text) if use_graph_score else 0.0
            c["section_weight"] = section_weight(qtype, role, section) if use_section_score else 1.0
            c["rerank_disabled"] = True
            out.append(c)
        return out

    scored = []

    for idx, c in enumerate(pool):
        text = c.get("text", "")
        role = c.get("role", "")
        section = c.get("section", "")

        if not text:
            continue

        original_rank = c.get("rank", idx + 1)
        rank_score = 1.0 / max(original_rank, 1)

        lex_score = lexical_overlap_score(question, text)
        phrase_score = exact_phrase_bonus(question, text)
        graph_score = graph_entity_score(graph_entities, text) if use_graph_score else 0.0
        sec_score = section_weight(qtype, role, section) if use_section_score else 1.0

        source_bonus = 0.06 if c.get("from_lightrag") else 0.0

        token_len = len(simple_tokenize(text))

        if token_len < 15:
            length_penalty = 0.75
        elif token_len > 450:
            length_penalty = 0.85
        else:
            length_penalty = 1.0

        final_score = (
            0.15 * rank_score
            + 0.25 * lex_score
            + 0.15 * phrase_score
            + 0.30 * graph_score
            + 0.15 * sec_score
            + source_bonus
        ) * length_penalty

        c = dict(c)
        c["qasper_question_type"] = qtype
        c["rerank_score"] = final_score
        c["rank_score"] = rank_score
        c["lexical_score"] = lex_score
        c["phrase_score"] = phrase_score
        c["graph_score"] = graph_score
        c["section_weight"] = sec_score
        c["rerank_disabled"] = False

        scored.append(c)

    scored.sort(key=lambda x: x.get("rerank_score", 0.0), reverse=True)

    return scored[:top_k]


# ============================================================
# 8. Concise evidence-constrained answer generation
# ============================================================

def build_concise_answer_prompt(
    question: str,
    evidence_chunks: List[Dict[str, Any]],
    is_yes_no: bool = False,
    max_evidence_chars: int = 6000,
) -> str:
    evidence_blocks = []
    total_chars = 0

    for idx, c in enumerate(evidence_chunks, start=1):
        text = c.get("text", "").strip()
        section = c.get("section", "")
        role = c.get("role", "")

        if not text:
            continue

        block = (
            f"[Evidence {idx}]\n"
            f"SECTION: {section}\n"
            f"ROLE: {role}\n"
            f"TEXT: {text}"
        )

        if total_chars + len(block) > max_evidence_chars:
            break

        evidence_blocks.append(block)
        total_chars += len(block)

    evidence_text = "\n\n".join(evidence_blocks)

    if is_yes_no:
        answer_rule = (
            "If the question is a yes/no question, start with 'Yes' or 'No', "
            "then give a very short explanation."
        )
    else:
        answer_rule = (
            "Answer in one concise sentence. "
            "Use no more than 35 words unless the question explicitly asks for results, lists, or comparisons."
        )

    prompt = f"""
You are answering a question about a scientific paper.

Use ONLY the evidence provided below.
Do not use outside knowledge.
Do not include references, citations, bullet points, markdown, or background explanations.
Do not say "Based on the context" or "According to the evidence".

{answer_rule}

If the evidence is insufficient, answer exactly:
Unanswerable.

Question:
{question}

Evidence:
{evidence_text}

Answer:
""".strip()

    return prompt


def clean_answer(answer: str) -> str:
    answer = str(answer).strip()

    prefixes = [
        "Based on the context,",
        "Based on the provided context,",
        "According to the evidence,",
        "According to the provided evidence,",
        "The answer is:",
        "Answer:",
    ]

    for prefix in prefixes:
        if answer.lower().startswith(prefix.lower()):
            answer = answer[len(prefix):].strip()

    answer = re.sub(r"^\s*[-*]\s+", "", answer).strip()

    answer = re.split(r"\n\s*#+\s*references", answer, flags=re.IGNORECASE)[0].strip()
    answer = re.split(r"\n\s*references\s*:", answer, flags=re.IGNORECASE)[0].strip()

    return answer


async def generate_concise_answer(
    question: str,
    evidence_chunks: List[Dict[str, Any]],
    is_yes_no: bool = False,
) -> str:
    if not evidence_chunks:
        return "Unanswerable."

    prompt = build_concise_answer_prompt(
        question=question,
        evidence_chunks=evidence_chunks,
        is_yes_no=is_yes_no,
    )

    answer = await deepseek_complete(
        prompt=prompt,
        system_prompt=(
            "You are a concise scientific paper QA assistant. "
            "Answer briefly and only from the provided evidence."
        ),
        temperature=0.0,
        max_tokens=128,
    )

    return clean_answer(answer)


# ============================================================
# 9. LightRAG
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


async def query_lightrag_answer(rag: LightRAG, question: str, mode: str) -> str:
    """
    原始 LightRAG 答案生成，用于 no_concise 消融。
    """
    result = await rag.aquery(
        question,
        param=QueryParam(mode=mode),
    )
    return str(result).strip()


async def query_lightrag_context(rag: LightRAG, question: str, mode: str) -> Tuple[str, str]:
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
# 10. Main
# ============================================================

async def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--base_mode",
        type=str,
        default="hybrid",
        choices=["naive", "local", "global", "hybrid"],
        help="Base LightRAG retrieval mode.",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Limit number of questions for debugging. 0 means all.",
    )

    parser.add_argument(
        "--top_k",
        type=int,
        default=5,
        help="Number of final reranked evidence chunks.",
    )

    parser.add_argument(
        "--candidate_k",
        type=int,
        default=30,
        help="Number of same-paper graph-guided candidate chunks.",
    )

    parser.add_argument(
        "--graph_entity_k",
        type=int,
        default=30,
        help="Maximum number of graph entities extracted from LightRAG context.",
    )

    parser.add_argument(
        "--ablation",
        type=str,
        default="full",
        choices=ABLATION_CHOICES,
        help=(
            "Ablation setting: full, no_graph, no_paper, "
            "no_section, no_rerank, no_concise."
        ),
    )

    args = parser.parse_args()

    ablation_config = get_ablation_config(args.ablation)

    ANSWER_DIR.mkdir(parents=True, exist_ok=True)

    if args.ablation == "full":
        output_mode = f"{args.base_mode}_graph_guided"
    else:
        output_mode = f"{args.base_mode}_graph_guided_{args.ablation}"
    output_file = ANSWER_DIR / f"qasper_{output_mode}.jsonl"

    print("=" * 80)
    print("Graph-Guided QASPER-LightRAG")
    print(f"Base mode      : {args.base_mode}")
    print(f"Output mode    : {output_mode}")
    print(f"Output file    : {output_file}")
    print(f"Ablation       : {args.ablation}")
    print(f"Ablation config: {ablation_config}")
    print(f"DeepSeek model : {DEEPSEEK_MODEL}")
    print(f"Storage dir    : {STORAGE_DIR}")
    print(f"Document dir   : {DOCUMENT_DIR}")
    print("=" * 80)

    questions = load_questions(limit=args.limit)
    print(f"Loaded questions: {len(questions)}")

    rag = await build_rag()

    success_count = 0
    error_count = 0
    no_context_count = 0
    no_evidence_count = 0

    with open(output_file, "w", encoding="utf-8") as fout:
        for item in tqdm(questions, desc=f"Graph-Guided {args.base_mode}"):
            try:
                question = item.get("question", "")
                paper_id = item.get("paper_id", "")

                raw_context, context_error = await query_lightrag_context(
                    rag=rag,
                    question=question,
                    mode=args.base_mode,
                )

                graph_entities_raw = extract_graph_entities_from_context(
                    raw_context,
                    max_entities=args.graph_entity_k,
                )

                graph_entities = (
                    graph_entities_raw
                    if ablation_config["use_graph"]
                    else []
                )

                lightrag_chunks_all = parse_lightrag_source_chunks(
                    raw_context,
                    max_chunks=30,
                )

                if ablation_config["use_paper_constraint"]:
                    lightrag_chunks_for_rerank = filter_chunks_by_paper(
                        chunks=lightrag_chunks_all,
                        paper_id=paper_id,
                    )
                else:
                    # no_paper 消融：允许跨论文 LightRAG source chunks 进入候选池。
                    lightrag_chunks_for_rerank = lightrag_chunks_all

                graph_guided_candidates = retrieve_same_paper_graph_guided(
                    question=question,
                    paper_id=paper_id,
                    graph_entities=graph_entities,
                    top_k=args.candidate_k,
                    use_graph=ablation_config["use_graph"],
                )

                reranked_chunks = rerank_graph_guided_evidence(
                    question=question,
                    paper_id=paper_id,
                    graph_entities=graph_entities,
                    lightrag_chunks=lightrag_chunks_for_rerank,
                    paper_candidates=graph_guided_candidates,
                    top_k=args.top_k,
                    use_graph_score=ablation_config["use_graph"],
                    use_section_score=ablation_config["use_section"],
                    use_rerank=ablation_config["use_rerank"],
                )

                retrieved_evidence = [
                    c.get("text", "").strip()
                    for c in reranked_chunks
                    if c.get("text", "").strip()
                ]

                if ablation_config["use_concise"]:
                    prediction = await generate_concise_answer(
                        question=question,
                        evidence_chunks=reranked_chunks,
                        is_yes_no=item.get("is_yes_no", False),
                    )
                    answer_style = "graph_guided_concise_evidence_constrained"
                else:
                    # no_concise 消融：使用原始 LightRAG 长答案生成。
                    prediction = await query_lightrag_answer(
                        rag=rag,
                        question=question,
                        mode=args.base_mode,
                    )
                    answer_style = "lightrag_default_generation"

                if not raw_context or context_error:
                    no_context_count += 1

                if not retrieved_evidence:
                    no_evidence_count += 1

                record = {
                    "id": item.get("id", ""),
                    "paper_id": paper_id,
                    "question": question,

                    "gold_answers": item.get("gold_answers", []),
                    "gold_evidence": item.get("gold_evidence", []),
                    "answer_types": item.get("answer_types", []),
                    "is_unanswerable": item.get("is_unanswerable", False),
                    "is_yes_no": item.get("is_yes_no", False),
                    "yes_no_value": item.get("yes_no_value", None),

                    "prediction": prediction,

                    "retrieved_context": raw_context,
                    "retrieved_evidence": retrieved_evidence,
                    "retrieved_chunks": reranked_chunks,
                    "retrieved_para_ids": [c.get("para_id", "") for c in reranked_chunks],
                    "retrieved_sections": [c.get("section", "") for c in reranked_chunks],
                    "retrieved_roles": [c.get("role", "") for c in reranked_chunks],
                    "retrieved_source_types": [c.get("source_type", "") for c in reranked_chunks],

                    "graph_entities": graph_entities,
                    "graph_entities_raw": graph_entities_raw,
                    "num_graph_entities": len(graph_entities),
                    "num_graph_entities_raw": len(graph_entities_raw),
                    "num_lightrag_chunks_all": len(lightrag_chunks_all),
                    "num_lightrag_chunks_same_paper": len(filter_chunks_by_paper(lightrag_chunks_all, paper_id)),
                    "num_lightrag_chunks_used_for_rerank": len(lightrag_chunks_for_rerank),
                    "num_graph_guided_candidates": len(graph_guided_candidates),
                    "num_reranked_chunks": len(reranked_chunks),

                    "qasper_question_type": classify_qasper_question(question),
                    "base_mode": args.base_mode,
                    "mode": output_mode,
                    "answer_style": answer_style,
                    "ablation": args.ablation,
                    "ablation_config": ablation_config,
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

                    "graph_entities": [],
                    "graph_entities_raw": [],
                    "num_graph_entities": 0,
                    "num_graph_entities_raw": 0,
                    "num_lightrag_chunks_all": 0,
                    "num_lightrag_chunks_same_paper": 0,
                    "num_graph_guided_candidates": 0,
                    "num_reranked_chunks": 0,

                    "mode": output_mode,
                    "base_mode": args.base_mode,
                    "answer_style": "error",
                    "ablation": args.ablation,
                    "ablation_config": ablation_config,
                    "llm": DEEPSEEK_MODEL,
                    "context_error": "",
                    "error": str(e),
                }

                error_count += 1

            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            fout.flush()

    print("\nFinished Graph-Guided QASPER-LightRAG.")
    print(f"Success     : {success_count}")
    print(f"Error       : {error_count}")
    print(f"No context  : {no_context_count}")
    print(f"No evidence : {no_evidence_count}")
    print(f"Output      : {output_file}")


if __name__ == "__main__":
    asyncio.run(main())