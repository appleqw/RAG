import re
import json
import math
import argparse
from pathlib import Path
from collections import Counter, defaultdict
from typing import Any, Dict, List, Tuple, Optional

import pandas as pd
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parents[1]
ANSWER_DIR = ROOT_DIR / "outputs" / "answers"
EVAL_DIR = ROOT_DIR / "outputs" / "eval"


# =========================
# 1. 基础文本处理
# =========================

def normalize_answer(s: str) -> str:
    if s is None:
        return ""

    s = str(s).lower()
    s = re.sub(r"<.*?>", " ", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = " ".join(s.split())

    return s


def tokenize(s: str) -> List[str]:
    s = normalize_answer(s)
    return s.split() if s else []


def safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    data = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))

    return data


# =========================
# 2. 答案准确性指标
# =========================

def exact_match_score(prediction: str, gold: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(gold))


def f1_score(prediction: str, gold: str) -> float:
    pred_tokens = tokenize(prediction)
    gold_tokens = tokenize(gold)

    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())

    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)

    return 2 * precision * recall / (precision + recall)


def max_over_gold(metric_fn, prediction: str, gold_answers: List[str]) -> float:
    if not gold_answers:
        return 0.0
    return max(metric_fn(prediction, gold) for gold in gold_answers)


def rouge_l_score(prediction: str, gold: str) -> float:
    pred_tokens = tokenize(prediction)
    gold_tokens = tokenize(gold)

    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0

    lcs = lcs_length(pred_tokens, gold_tokens)

    precision = lcs / len(pred_tokens)
    recall = lcs / len(gold_tokens)

    if precision + recall == 0:
        return 0.0

    return 2 * precision * recall / (precision + recall)


def lcs_length(a: List[str], b: List[str]) -> int:
    m, n = len(a), len(b)
    dp = [0] * (n + 1)

    for i in range(1, m + 1):
        prev = 0
        for j in range(1, n + 1):
            temp = dp[j]
            if a[i - 1] == b[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = temp

    return dp[n]


def parse_yes_no(text: str) -> Optional[bool]:
    text_norm = normalize_answer(text)

    if re.search(r"\b(true|yes)\b", text_norm):
        return True

    if re.search(r"\b(false|no)\b", text_norm):
        return False

    return None


def is_unanswerable_prediction(text: str) -> bool:
    text_norm = normalize_answer(text)

    patterns = [
        "unanswerable",
        "not answerable",
        "cannot be answered",
        "can not be answered",
        "not enough information",
        "not provided",
        "not mentioned",
        "no evidence",
        "no context",
        "unable to answer",
    ]

    return any(p in text_norm for p in patterns)


# =========================
# 3. Evidence / Retrieval 指标
# =========================

def text_match_score(a: str, b: str) -> float:
    """
    用 token-F1 衡量 evidence 文本和 retrieved chunk 的重合。
    """
    return f1_score(a, b)


def build_hit_list(
    retrieved_evidence: List[str],
    gold_evidence: List[str],
    threshold: float = 0.25,
) -> List[int]:
    """
    返回每个 retrieved chunk 是否命中任意 gold evidence。
    """
    hits = []

    for retrieved in retrieved_evidence:
        hit = 0
        for gold in gold_evidence:
            if text_match_score(retrieved, gold) >= threshold:
                hit = 1
                break
        hits.append(hit)

    return hits


def evidence_precision_recall_f1(
    retrieved_evidence: List[str],
    gold_evidence: List[str],
    threshold: float = 0.25,
) -> Tuple[float, float, float]:
    if not gold_evidence and not retrieved_evidence:
        return 1.0, 1.0, 1.0

    if not gold_evidence:
        return 0.0, 0.0, 0.0

    if not retrieved_evidence:
        return 0.0, 0.0, 0.0

    matched_gold = set()
    matched_pred = set()

    for i, pred in enumerate(retrieved_evidence):
        for j, gold in enumerate(gold_evidence):
            if text_match_score(pred, gold) >= threshold:
                matched_pred.add(i)
                matched_gold.add(j)

    precision = safe_div(len(matched_pred), len(retrieved_evidence))
    recall = safe_div(len(matched_gold), len(gold_evidence))
    f1 = safe_div(2 * precision * recall, precision + recall)

    return precision, recall, f1


def recall_at_k(
    retrieved_evidence: List[str],
    gold_evidence: List[str],
    k: int = 5,
    threshold: float = 0.25,
) -> float:
    if not gold_evidence:
        return 0.0

    topk = retrieved_evidence[:k]
    matched_gold = set()

    for pred in topk:
        for j, gold in enumerate(gold_evidence):
            if text_match_score(pred, gold) >= threshold:
                matched_gold.add(j)

    return safe_div(len(matched_gold), len(gold_evidence))


def precision_at_k(
    retrieved_evidence: List[str],
    gold_evidence: List[str],
    k: int = 5,
    threshold: float = 0.25,
) -> float:
    if k <= 0:
        return 0.0

    topk = retrieved_evidence[:k]

    if not topk:
        return 0.0

    hits = build_hit_list(topk, gold_evidence, threshold)
    return safe_div(sum(hits), len(topk))


def mrr_score(
    retrieved_evidence: List[str],
    gold_evidence: List[str],
    threshold: float = 0.25,
) -> float:
    if not gold_evidence:
        return 0.0

    hits = build_hit_list(retrieved_evidence, gold_evidence, threshold)

    for idx, hit in enumerate(hits, start=1):
        if hit:
            return 1.0 / idx

    return 0.0


def ndcg_at_k(
    retrieved_evidence: List[str],
    gold_evidence: List[str],
    k: int = 5,
    threshold: float = 0.25,
) -> float:
    if not gold_evidence:
        return 0.0

    hits = build_hit_list(retrieved_evidence[:k], gold_evidence, threshold)

    dcg = 0.0
    for i, rel in enumerate(hits, start=1):
        dcg += rel / math.log2(i + 1)

    ideal_hits = [1] * min(len(gold_evidence), k)
    idcg = 0.0
    for i, rel in enumerate(ideal_hits, start=1):
        idcg += rel / math.log2(i + 1)

    return safe_div(dcg, idcg)


# =========================
# 4. Citation / Faithfulness 指标
# =========================

def citation_precision_recall(
    cited_evidence: List[str],
    gold_evidence: List[str],
    threshold: float = 0.25,
) -> Tuple[float, float]:
    """
    如果你的系统没有单独输出 citation，就默认把 retrieved_evidence 当作 citation。
    """
    if not cited_evidence and not gold_evidence:
        return 1.0, 1.0

    if not cited_evidence:
        return 0.0, 0.0

    if not gold_evidence:
        return 0.0, 0.0

    matched_citations = set()
    matched_gold = set()

    for i, cite in enumerate(cited_evidence):
        for j, gold in enumerate(gold_evidence):
            if text_match_score(cite, gold) >= threshold:
                matched_citations.add(i)
                matched_gold.add(j)

    precision = safe_div(len(matched_citations), len(cited_evidence))
    recall = safe_div(len(matched_gold), len(gold_evidence))

    return precision, recall


def split_claims_heuristic(answer: str) -> List[str]:
    """
    简单 claim 拆分。
    对 QASPER 简短答案来说，通常 1 个句子就是 1 个 claim。
    """
    if not answer:
        return []

    answer = str(answer).strip()

    # 去掉常见前缀
    answer = re.sub(
        r"^(based on the context|based on the provided context|according to the evidence|answer)\s*[:,]\s*",
        "",
        answer,
        flags=re.IGNORECASE,
    )

    parts = re.split(r"[.;\n]+", answer)

    claims = []
    for p in parts:
        p = p.strip()
        if len(tokenize(p)) >= 3:
            claims.append(p)

    return claims


def claim_coverage_score(claim: str, evidence: str) -> float:
    """
    判断 claim 是否被 evidence 支持时，不再用 claim-context F1。
    而是计算 claim 中有多少 token 被 evidence 覆盖。
    这样不会因为 evidence 很长而被惩罚。
    """
    claim_tokens = tokenize(claim)
    evidence_tokens = tokenize(evidence)

    if not claim_tokens or not evidence_tokens:
        return 0.0

    claim_counter = Counter(claim_tokens)
    evidence_counter = Counter(evidence_tokens)

    common = claim_counter & evidence_counter
    num_same = sum(common.values())

    return num_same / len(claim_tokens)


def claim_supported_by_evidence_list(
    claim: str,
    evidence_list: List[str],
    coverage_threshold: float = 0.50,
    f1_threshold: float = 0.20,
) -> bool:
    """
    一个 claim 只要被任意 evidence chunk 支持，就认为 supported。
    同时使用 coverage 和 token-F1 两种条件。
    """
    if not claim or not evidence_list:
        return False

    for ev in evidence_list:
        if not ev:
            continue

        coverage = claim_coverage_score(claim, ev)
        token_f1 = f1_score(claim, ev)

        if coverage >= coverage_threshold or token_f1 >= f1_threshold:
            return True

    return False


def faithfulness_heuristic(
    answer: str,
    evidence_list: List[str],
) -> Tuple[float, float, float]:
    """
    基于 retrieved_evidence 计算 faithfulness。
    不再使用 raw retrieved_context。
    """
    if is_unanswerable_prediction(answer):
        return 1.0, 1.0, 0.0

    claims = split_claims_heuristic(answer)

    if not claims:
        return -1.0, -1.0, -1.0

    supported = 0

    for claim in claims:
        if claim_supported_by_evidence_list(claim, evidence_list):
            supported += 1

    supported_claim_ratio = safe_div(supported, len(claims))
    hallucination_rate = 1.0 - supported_claim_ratio
    faithfulness = supported_claim_ratio

    return faithfulness, supported_claim_ratio, hallucination_rate


# =========================
# 5. BERTScore，可选
# =========================

def compute_bertscore_batch(predictions: List[str], references: List[str]) -> List[float]:
    """
    需要安装：
    pip install bert-score
    如果没有安装，则返回 -1。
    """
    try:
        from bert_score import score
    except Exception:
        return [-1.0] * len(predictions)

    if not predictions:
        return []

    P, R, F1 = score(
        predictions,
        references,
        lang="en",
        verbose=False,
        rescale_with_baseline=True,
    )

    return [float(x) for x in F1]


def choose_best_reference_for_bertscore(prediction: str, gold_answers: List[str]) -> str:
    if not gold_answers:
        return ""

    # 用 token-F1 先选一个最接近的 reference，避免多参考答案时不好算。
    best_gold = max(gold_answers, key=lambda g: f1_score(prediction, g))
    return best_gold


# =========================
# 6. 单条样本评价
# =========================

def evaluate_one_item(
    item: Dict[str, Any],
    evidence_threshold: float = 0.25,
    k: int = 5,
) -> Dict[str, Any]:
    prediction = item.get("prediction", "") or ""
    gold_answers = item.get("gold_answers", []) or []
    gold_evidence = item.get("gold_evidence", []) or []
    retrieved_evidence = item.get("retrieved_evidence", []) or []
    retrieved_context = item.get("retrieved_context", "") or ""

    if not retrieved_context and retrieved_evidence:
        retrieved_context = "\n".join(retrieved_evidence)

    # 答案层
    em = max_over_gold(exact_match_score, prediction, gold_answers)
    answer_f1 = max_over_gold(f1_score, prediction, gold_answers)
    rouge_l = max_over_gold(rouge_l_score, prediction, gold_answers)

    # yes/no
    is_yes_no = bool(item.get("is_yes_no", False))
    yes_no_value = item.get("yes_no_value", None)
    pred_yes_no = parse_yes_no(prediction)

    if is_yes_no and yes_no_value is not None and pred_yes_no is not None:
        yes_no_acc = float(bool(pred_yes_no) == bool(yes_no_value))
    elif is_yes_no:
        yes_no_acc = 0.0
    else:
        yes_no_acc = -1.0

    # unanswerable
    is_unanswerable = bool(item.get("is_unanswerable", False))
    pred_unanswerable = is_unanswerable_prediction(prediction)

    if is_unanswerable:
        unanswerable_acc = float(pred_unanswerable)
    else:
        unanswerable_acc = -1.0

    # evidence 层
    # 如果 gold_evidence 为空，说明该样本无法评价 evidence，设为 -1，汇总时忽略
    if not gold_evidence:
        ev_p = ev_r = ev_f1 = -1.0
        r_at_k = p_at_k = mrr = ndcg = -1.0
        citation_p = citation_r = -1.0
    else:
        ev_p, ev_r, ev_f1 = evidence_precision_recall_f1(
            retrieved_evidence=retrieved_evidence,
            gold_evidence=gold_evidence,
            threshold=evidence_threshold,
        )

        r_at_k = recall_at_k(
            retrieved_evidence=retrieved_evidence,
            gold_evidence=gold_evidence,
            k=k,
            threshold=evidence_threshold,
        )

        p_at_k = precision_at_k(
            retrieved_evidence=retrieved_evidence,
            gold_evidence=gold_evidence,
            k=k,
            threshold=evidence_threshold,
        )

        mrr = mrr_score(
            retrieved_evidence=retrieved_evidence,
            gold_evidence=gold_evidence,
            threshold=evidence_threshold,
        )

        ndcg = ndcg_at_k(
            retrieved_evidence=retrieved_evidence,
            gold_evidence=gold_evidence,
            k=k,
            threshold=evidence_threshold,
        )

        cited_evidence = item.get("citations", None)
        if cited_evidence is None:
            cited_evidence = retrieved_evidence

        citation_p, citation_r = citation_precision_recall(
            cited_evidence=cited_evidence,
            gold_evidence=gold_evidence,
            threshold=evidence_threshold,
        )

    # faithfulness 层
    # 优先使用真正用于生成答案/评价的 retrieved_evidence，而不是 raw retrieved_context
    evidence_for_faithfulness = retrieved_evidence

    if not evidence_for_faithfulness and retrieved_context:
        evidence_for_faithfulness = [retrieved_context]

    faithfulness, supported_claim_ratio, hallucination_rate = faithfulness_heuristic(
        answer=prediction,
        evidence_list=evidence_for_faithfulness,
    )

    return {
        "id": item.get("id", ""),
        "paper_id": item.get("paper_id", ""),
        "mode": item.get("mode", ""),
        "question": item.get("question", ""),
        "prediction": prediction,
        "num_gold_answers": len(gold_answers),
        "num_gold_evidence": len(gold_evidence),
        "num_retrieved_evidence": len(retrieved_evidence),

        # 答案准确性
        "exact_match": em,
        "answer_f1": answer_f1,
        "rouge_l": rouge_l,
        "yes_no_accuracy": yes_no_acc,

        # 检索证据能力
        "evidence_precision": ev_p,
        "evidence_recall": ev_r,
        "evidence_f1": ev_f1,
        f"recall_at_{k}": r_at_k,
        f"precision_at_{k}": p_at_k,
        "mrr": mrr,
        f"ndcg_at_{k}": ndcg,
        "citation_precision": citation_p,
        "citation_recall": citation_r,

        # 可信度
        "unanswerable_accuracy": unanswerable_acc,
        "faithfulness": faithfulness,
        "supported_claim_ratio": supported_claim_ratio,
        "hallucination_rate": hallucination_rate,

        # debug
        "is_unanswerable": is_unanswerable,
        "is_yes_no": is_yes_no,
        "error": item.get("error", ""),
    }


# =========================
# 7. 汇总
# =========================

def mean_ignore_negative(values: List[float]) -> float:
    valid = [v for v in values if v >= 0]
    if not valid:
        return -1.0
    return sum(valid) / len(valid)


def summarize(df: pd.DataFrame, k: int = 5) -> Dict[str, float]:
    metrics = [
        "exact_match",
        "answer_f1",
        "rouge_l",
        "bertscore_f1",
        "yes_no_accuracy",
        "evidence_precision",
        "evidence_recall",
        "evidence_f1",
        f"recall_at_{k}",
        f"precision_at_{k}",
        "mrr",
        f"ndcg_at_{k}",
        "citation_precision",
        "citation_recall",
        "unanswerable_accuracy",
        "faithfulness",
        "supported_claim_ratio",
        "hallucination_rate",
    ]

    summary = {}

    for m in metrics:
        if m not in df.columns:
            continue
        summary[m] = mean_ignore_negative(df[m].tolist())

    summary["num_samples"] = len(df)
    summary["num_errors"] = int((df["error"].fillna("") != "").sum()) if "error" in df.columns else 0
    summary["num_no_context"] = int((df["num_retrieved_evidence"] == 0).sum())

    return summary


# =========================
# 8. 主函数
# =========================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="hybrid", help="naive/local/global/hybrid")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--evidence_threshold", type=float, default=0.25)
    parser.add_argument("--use_bertscore", action="store_true")
    args = parser.parse_args()

    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    input_file = ANSWER_DIR / f"qasper_{args.mode}.jsonl"

    if not input_file.exists():
        raise FileNotFoundError(f"Answer file not found: {input_file}")

    print(f"Loading answers from: {input_file}")
    data = load_jsonl(input_file)
    print(f"Loaded samples: {len(data)}")

    rows = []

    for item in tqdm(data, desc=f"Evaluating {args.mode}"):
        rows.append(
            evaluate_one_item(
                item=item,
                evidence_threshold=args.evidence_threshold,
                k=args.k,
            )
        )

    df = pd.DataFrame(rows)

    # BERTScore 单独批量计算
    if args.use_bertscore:
        print("Computing BERTScore. This may take some time...")
        predictions = []
        references = []

        for item in data:
            pred = item.get("prediction", "") or ""
            golds = item.get("gold_answers", []) or []
            ref = choose_best_reference_for_bertscore(pred, golds)

            predictions.append(pred)
            references.append(ref)

        bert_scores = compute_bertscore_batch(predictions, references)
        df["bertscore_f1"] = bert_scores
    else:
        df["bertscore_f1"] = -1.0

    detail_file = EVAL_DIR / f"qasper_{args.mode}_details.csv"
    summary_file = EVAL_DIR / f"qasper_{args.mode}_summary.json"

    df.to_csv(detail_file, index=False, encoding="utf-8-sig")

    summary = summarize(df, k=args.k)

    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\nEvaluation finished.")
    print(f"Detail file : {detail_file}")
    print(f"Summary file: {summary_file}")

    print("\nSummary:")
    for k, v in summary.items():
        if isinstance(v, float):
            print(f"{k:25s}: {v:.4f}")
        else:
            print(f"{k:25s}: {v}")


if __name__ == "__main__":
    main()