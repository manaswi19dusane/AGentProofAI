import hashlib
import re
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import yaml
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.rag.models import Chunk, DocumentMetadata
from app.security.pii_detector import mask


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_file(path: Path, source: str) -> tuple[DocumentMetadata, str] | None:
    text = path.read_text(encoding="utf-8-sig").strip()
    if not text:
        return None
    attributes = {}
    if text.startswith("---\n"):
        header, delimiter, text = text[4:].partition("\n---\n")
        if not delimiter:
            raise ValueError(f"Invalid front matter in {source}")
        attributes = yaml.safe_load(header) or {}
        if not isinstance(attributes, dict):
            raise ValueError(f"Expected a metadata object in {source}")
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(line.rstrip() for line in text.splitlines())).strip()
    if not text:
        return None
    defaults = {
        "document_id": str(uuid5(NAMESPACE_URL, f"agentproof:document:{source}")),
        "title": path.stem.replace("-", " ").title(),
        "category": "general",
        "version": "1.0",
    }
    metadata = DocumentMetadata.model_validate({
        **defaults, **attributes, "source": source,
        "version": str(attributes.get("version", defaults["version"])),
    })
    return metadata, text


def load_chunks(root: Path, size: int, overlap: int) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    documents: dict[str, str] = {}
    seen_content: set[str] = set()
    chunks: list[Chunk] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".md", ".txt"}:
            continue
        source = path.relative_to(root).as_posix()
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            continue
        parsed = parse_file(path, source)
        if parsed is None:
            continue
        metadata, text = parsed
        if mask(metadata.document_id)[1] or mask(source)[1]:
            continue
        text, _ = mask(text)
        metadata = metadata.model_copy(update={
            field: mask(getattr(metadata, field))[0] for field in ("title", "category", "version")
        })
        fingerprint = digest(text)
        if metadata.document_id in documents and documents[metadata.document_id] != fingerprint:
            raise ValueError(f"Conflicting content for document ID {metadata.document_id}")
        documents[metadata.document_id] = fingerprint
        if fingerprint in seen_content:
            continue
        seen_content.add(fingerprint)
        chunk_hashes: set[str] = set()
        for content in splitter.split_text(text):
            content_hash = digest(content)
            if content_hash in chunk_hashes:
                continue
            chunk_hashes.add(content_hash)
            chunk_id = str(uuid5(NAMESPACE_URL, f"agentproof:chunk:{metadata.document_id}:{content_hash}"))
            chunks.append(Chunk(**metadata.model_dump(), chunk_id=chunk_id,
                                content=content, content_hash=content_hash))
    return chunks
