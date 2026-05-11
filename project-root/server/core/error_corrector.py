"""
[Stage 5] OCR 오류 패턴 보정.
PDF 데이터.pdf core/error_corrector.py + 데이터_처리_순서.pdf Stage 5 그대로.

MVP: 규칙 사전(json) 기반 교정.
고도화: KoBART 파인튜닝 모델 (model_구성.pdf 모델2).
"""
from __future__ import annotations

import json
from pathlib import Path


# =================================================================
# 규칙 사전 기반 교정 (MVP)
# =================================================================
def load_rule_dict(dict_path: str) -> dict[str, str]:
    """OCR 오류패턴 → 정답 매핑 사전 로드."""
    with open(dict_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{dict_path} is not a dict")
    return data


def correct_by_rule(word: str, rule_dict: dict[str, str]) -> str:
    """규칙 사전 기반 단어 교정. 매칭 없으면 원본 반환."""
    return rule_dict.get(word, word)


# =================================================================
# 딥러닝 기반 교정 (고도화: KoBART)
# =================================================================
def load_dl_model(model_path: str):
    """학습된 KoBART 모델 + 토크나이저 로드. (transformers 의존)."""
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
    model.eval()
    return model, tokenizer


def correct_by_dl_model(
    words: list[str],
    model,
    tokenizer,
    batch_size: int = 16,
    max_length: int = 32,
    beam_size: int = 4,
) -> list[str]:
    """단어 리스트를 KoBART 모델로 교정."""
    import torch

    if not words:
        return []

    corrected: list[str] = []
    with torch.no_grad():
        for i in range(0, len(words), batch_size):
            batch = words[i : i + batch_size]
            enc = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            generated = model.generate(
                **enc,
                num_beams=beam_size,
                max_length=max_length,
                early_stopping=True,
            )
            decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
            corrected.extend(decoded)
    return corrected


# =================================================================
# 교정 대상 선별 / 통합 실행
# =================================================================
def select_correction_target(
    ocr_results: list[dict],
    threshold: float = 0.6,
) -> tuple[list[dict], list[dict]]:
    """신뢰도 기준으로 교정 대상/비대상 분리."""
    targets = [r for r in ocr_results if r["confidence"] < threshold]
    non_targets = [r for r in ocr_results if r["confidence"] >= threshold]
    return targets, non_targets


def run_error_correction(
    ocr_results: list[dict],
    conf_threshold: float = 0.6,
    use_dl: bool = False,
    rule_dict_path: str | None = None,
    dl_model_path: str | None = None,
) -> list[dict]:
    """오류 교정 통합 실행.

    반환: ocr_results 와 동일 구조 + corrected: bool 필드.
    """
    targets, non_targets = select_correction_target(ocr_results, conf_threshold)

    if use_dl and dl_model_path:
        model, tokenizer = load_dl_model(dl_model_path)
        input_words = [t["text"] for t in targets]
        corrected_words = correct_by_dl_model(input_words, model, tokenizer)
        for t, c in zip(targets, corrected_words):
            original = t["text"]
            t = dict(t)
            t["text"] = c
            t["corrected"] = (c != original)
        # Note: dict 복사가 위 루프에서 즉시 반영되도록 재구성
        new_targets = []
        for t, c in zip(targets, corrected_words):
            original = t["text"]
            new_t = dict(t)
            new_t["text"] = c
            new_t["corrected"] = (c != original)
            new_targets.append(new_t)
        targets = new_targets
    else:
        rule_dict: dict[str, str] = {}
        if rule_dict_path and Path(rule_dict_path).exists():
            rule_dict = load_rule_dict(rule_dict_path)
        new_targets = []
        for t in targets:
            original = t["text"]
            corrected_text = correct_by_rule(original, rule_dict)
            new_t = dict(t)
            new_t["text"] = corrected_text
            new_t["corrected"] = (corrected_text != original)
            new_targets.append(new_t)
        targets = new_targets

    final_non_targets = []
    for r in non_targets:
        new_r = dict(r)
        new_r["corrected"] = False
        final_non_targets.append(new_r)

    return targets + final_non_targets
