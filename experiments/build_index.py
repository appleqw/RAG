import sys
import json
import shutil
import argparse
import asyncio
from pathlib import Path
from typing import Any

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lightrag import LightRAG
from lightrag.utils import EmbeddingFunc

from experiments.config import (
    DOCUMENT_DIR,
    STORAGE_DIR,
    EMBEDDING_DIM,
)

from experiments.deepseek_client import deepseek_complete, DEEPSEEK_MODEL
from experiments.local_embedding import local_embedding_func


def reset_storage_dir() -> None:
    """
    删除旧 LightRAG 索引。

    注意：
    如果 prepare_qasper.py 改了文档内容，比如新增 [PARA_ID] / [SECTION] / [ROLE]，
    就必须删除旧索引重新构建。
    """
    if STORAGE_DIR.exists():
        print(f"[RESET] Removing old storage dir: {STORAGE_DIR}")
        shutil.rmtree(STORAGE_DIR)

    STORAGE_DIR.mkdir(parents=True, exist_ok=True)


def check_document_format(text: str, file_name: str) -> None:
    """
    检查文档是否已经是新版 QASPER-aware 格式。
    """
    required_tags = ["[PARA_ID=", "[SECTION=", "[ROLE="]

    missing = [tag for tag in required_tags if tag not in text]

    if missing:
        print(
            f"[WARN] {file_name} may not contain QASPER-aware tags. "
            f"Missing: {missing}"
        )


def load_documents() -> list[Path]:
    if not DOCUMENT_DIR.exists():
        raise FileNotFoundError(
            f"Document dir not found: {DOCUMENT_DIR}\n"
            f"Please run experiments/prepare_qasper.py first."
        )

    files = sorted(DOCUMENT_DIR.glob("*.txt"))

    if not files:
        raise FileNotFoundError(
            f"No .txt documents found in: {DOCUMENT_DIR}\n"
            f"Please run experiments/prepare_qasper.py first."
        )

    return files


async def build_rag() -> LightRAG:
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)

    rag = LightRAG(
        working_dir=str(STORAGE_DIR),
        llm_model_func=deepseek_complete,
        embedding_func=EmbeddingFunc(
            embedding_dim=EMBEDDING_DIM,
            func=local_embedding_func,
        ),
    )

    if hasattr(rag, "initialize_storages"):
        maybe_coro = rag.initialize_storages()
        if asyncio.iscoroutine(maybe_coro):
            await maybe_coro

    return rag


async def maybe_finalize_storages(rag: LightRAG) -> None:
    """
    兼容不同版本 LightRAG。
    有些版本需要 finalize / flush storage，有些版本不需要。
    """
    for method_name in [
        "finalize_storages",
        "finalize_storage",
        "close",
    ]:
        if hasattr(rag, method_name):
            method = getattr(rag, method_name)
            result = method()
            if asyncio.iscoroutine(result):
                await result
            return


def write_build_manifest(
    files: list[Path],
    success_files: list[str],
    failed_files: list[dict[str, str]],
) -> None:
    manifest = {
        "document_dir": str(DOCUMENT_DIR),
        "storage_dir": str(STORAGE_DIR),
        "embedding_dim": EMBEDDING_DIM,
        "llm_model": DEEPSEEK_MODEL,
        "num_documents_found": len(files),
        "num_documents_success": len(success_files),
        "num_documents_failed": len(failed_files),
        "success_files": success_files,
        "failed_files": failed_files,
    }

    manifest_path = STORAGE_DIR / "build_manifest.json"

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"[INFO] Build manifest saved to: {manifest_path}")


async def insert_document(rag: LightRAG, text: str) -> None:
    """
    兼容新版/旧版 LightRAG。
    """
    if hasattr(rag, "ainsert"):
        await rag.ainsert(text)
    else:
        rag.insert(text)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Remove old LightRAG storage before building index.",
    )
    parser.add_argument(
        "--check_tags",
        action="store_true",
        help="Check whether documents contain [PARA_ID], [SECTION], [ROLE] tags.",
    )
    args = parser.parse_args()

    print("=" * 80)
    print("Build LightRAG Index for QASPER")
    print(f"Document dir : {DOCUMENT_DIR}")
    print(f"Storage dir  : {STORAGE_DIR}")
    print(f"LLM model    : {DEEPSEEK_MODEL}")
    print(f"Embedding dim: {EMBEDDING_DIM}")
    print("=" * 80)

    if args.reset:
        reset_storage_dir()
    else:
        STORAGE_DIR.mkdir(parents=True, exist_ok=True)
        print(
            "[WARN] --reset is not enabled. "
            "If you changed prepare_qasper.py, old index may conflict with new documents."
        )

    files = load_documents()
    print(f"Found {len(files)} documents.")

    rag = await build_rag()

    success_files = []
    failed_files = []

    for file in tqdm(files, desc="Inserting documents"):
        try:
            with open(file, "r", encoding="utf-8") as f:
                text = f.read()

            text = text.strip()

            if len(text) < 500:
                print(f"[SKIP] too short: {file.name}")
                continue

            if args.check_tags:
                check_document_format(text, file.name)

            await insert_document(rag, text)

            success_files.append(file.name)

        except Exception as e:
            error_msg = str(e)
            print(f"[ERROR] failed to insert {file.name}: {error_msg}")

            failed_files.append({
                "file": file.name,
                "error": error_msg,
            })

    await maybe_finalize_storages(rag)

    write_build_manifest(
        files=files,
        success_files=success_files,
        failed_files=failed_files,
    )

    print("\nDone.")
    print(f"Index built at     : {STORAGE_DIR}")
    print(f"Documents found    : {len(files)}")
    print(f"Documents inserted : {len(success_files)}")
    print(f"Documents failed   : {len(failed_files)}")


if __name__ == "__main__":
    asyncio.run(main())