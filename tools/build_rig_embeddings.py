"""Offline builder for ``inference/rig_vocab_emb.npz`` using ``intfloat/multilingual-e5-small`` (MIT).

Generates a tiny (~70 KB), zero-dependency, pure-NumPy semantic embedding table for generic
humanoid rig auto-mapping across English, Latin anatomy, game-rig abbreviations, and major
non-English languages (ES/FR/DE/PT/IT/JP/ZH/KO/RU).

Uses only Python stdlib + NumPy + ONNX Runtime (no PyTorch or HuggingFace transformers needed):
  1. Downloads ``onnx/model.onnx`` and ``tokenizer.json`` from HuggingFace into a temporary
     folder under ``build/packaging_cache/e5_small_tmp`` (gitignored).
  2. Runs a pure-Python SentencePiece Unigram Viterbi tokenizer + ONNX Runtime mean-pooled
     inference to embed 16 canonical rigging role prototypes and ~600 curated vocabulary tokens.
  3. Saves exact 384D cosine similarities (``role_sim``) plus 48D SVD-compressed float16
     embeddings into ``inference/rig_vocab_emb.npz``, runs a multilingual + typo self-test,
     and cleans up the temporary model download unless ``--keep-cache`` is passed.

Usage:
    python tools/build_rig_embeddings.py
    python tools/build_rig_embeddings.py --keep-cache
"""

import argparse
import json
import math
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_NPZ = REPO_ROOT / "inference" / "rig_vocab_emb.npz"
DEFAULT_CACHE_DIR = REPO_ROOT / "build" / "packaging_cache" / "e5_small_tmp"

MODEL_ID = "intfloat/multilingual-e5-small"
MODEL_LICENSE = "MIT"
HF_BASE_URL = f"https://huggingface.co/{MODEL_ID}/resolve/main"

# 16 side-agnostic canonical rigging roles (Left/Right is resolved separately via side tokens + 3D X).
# Curated multilingual, anatomical, and 3D rigging vocabulary.
# Tokens are deduplicated and normalized to lowercase before embedding.
CURATED_VOCAB_GROUPS: Dict[str, Tuple[str, ...]] = {
    "hips": (
        "hips", "hip", "pelvis", "pelvic", "pelv", "cog", "center", "centre", "root_hips", "body",
        "sacrum", "ilium", "waist_root", "butt", "seat",
        # ES / FR / DE / PT / IT
        "cadera", "caderas", "bassin", "hanche", "hanches",
        "becken", "huefte", "hüfte", "quadril", "quadris", "bacino", "anca",
        # JP (Kanji/Kana + Romaji) / ZH / KO / RU
        "腰", "骨盤", "センター", "koshi", "kotsuban", "盆骨", "臀部", "골반", "엉덩이", "таз", "бедра",
    ),
    "spine": (
        "spine", "spn", "lumbar", "waist", "abdomen", "belly", "midback", "lowerback", "back",
        "torso_lower", "vertebra", "stomach", "gut",
        # ES / FR / DE / PT / IT
        "columna", "espina", "espalda", "cintura", "colonne", "dos", "taille", "ventre",
        "wirbelsaeule", "wirbelsäule", "ruecken", "rücken", "lende", "bauch",
        "coluna", "espinha", "costas", "schiena", "vita",
        # JP / ZH / KO / RU
        "背骨", "脊椎", "上半身", "せぼね", "sebone", "脊柱", "腰椎", "척추", "허리", "позвоночник", "спина", "талия",
    ),
    "chest": (
        "chest", "chst", "ribcage", "rib", "ribs", "thorax", "sternum", "torso", "upperchest",
        "upper_torso", "upperback", "bust", "pec_root",
        # ES / FR / DE / PT / IT
        "pecho", "torax", "tórax", "costillas", "poitrine", "torse", "cage", "brust", "brustkorb",
        "oberkoerper", "oberkörper", "peito", "petto", "torace",
        # JP / ZH / KO / RU
        "胸", "胸部", "上半身2", "mune", "胸腔", "가슴", "흉부", "грудь", "грудная", "торс",
    ),
    "neck": (
        "neck", "nck", "nk", "cervical", "throat", "nape",
        # ES / FR / DE / PT / IT
        "cuello", "cervicales", "cou", "nuque", "hals", "nacken", "pescoco", "pescoço", "collo",
        # JP / ZH / KO / RU
        "首", "くび", "kubi", "脖子", "颈部", "목", "шея",
    ),
    "head": (
        "head", "hd", "skull", "cranium", "cranial", "crown", "noggin",
        # ES / FR / DE / PT / IT
        "cabeza", "craneo", "cráneo", "tete", "tête", "crane", "kopf", "schaedel", "schädel",
        "cabeca", "cabeça", "testa", "capo",
        # JP / ZH / KO / RU
        "頭", "あたま", "atama", "头", "头部", "머리", "голова", "череп",
    ),
    "collar": (
        "collar", "collarbone", "clavicle", "clavicular", "clav", "scapula", "shoulder_blade", "shldr_blade",
        # ES / FR / DE / PT / IT
        "clavicula", "clavícula", "omoplato", "omóplato", "clavicule", "omoplate",
        "schluesselbein", "schlüsselbein", "schulterblatt", "kragen",
        # JP / ZH / KO / RU
        "鎖骨", "肩甲骨", "肩", "sakotsu", "kata", "锁骨", "쇄골", "어깨뼈", "ключица", "лопатка",
    ),
    "upper_arm": (
        "upperarm", "upper_arm", "uparm", "uarm", "shoulder", "shldr", "shld", "humerus",
        "bicep", "biceps", "tricep", "triceps", "arm", "brachium", "deltoid_arm",
        # ES / FR / DE / PT / IT
        "hombro", "brazo", "humero", "húmero", "epaule", "épaule", "bras",
        "oberarm", "schulter", "braco", "braço", "ombro", "braccio", "spalla",
        # JP / ZH / KO / RU
        "腕", "上腕", "うで", "ude", "jouwan", "手臂", "上臂", "팔", "상완", "плечо", "рука",
    ),
    "forearm": (
        "forearm", "fore_arm", "lowerarm", "lower_arm", "loarm", "larm", "elbow", "elbw",
        "ulna", "radius", "brachioradialis",
        # ES / FR / DE / PT / IT
        "antebrazo", "codo", "avantbras", "avant_bras", "coude",
        "unterarm", "ellbogen", "ellenbogen", "antebraco", "antebraço", "cotovelo", "avambraccio", "gomito",
        # JP / ZH / KO / RU
        "ひじ", "肘", "前腕", "hiji", "zenwan", "前臂", "手肘", "팔꿈치", "전완", "предплечье", "локоть",
    ),
    "wrist": (
        "wrist", "wrst", "wrs", "hand", "hnd", "palm_root", "carpus", "manus",
        # ES / FR / DE / PT / IT
        "muneca", "muñeca", "mano", "poignet", "main", "handgelenk", "punho", "mao", "mão", "polso",
        # JP / ZH / KO / RU
        "手首", "手", "てくび", "tekubi", "te", "手腕", "손목", "손", "запястье", "кисть",
    ),
    "thigh": (
        "thigh", "thgh", "upperleg", "upper_leg", "upleg", "uleg", "femur", "leg", "quad",
        # ES / FR / DE / PT / IT
        "muslo", "pierna", "femur_es", "cuisse", "jambe", "oberschenkel", "schenkel", "bein",
        "coxa", "perna", "coscia", "gamba",
        # JP / ZH / KO / RU
        "太もも", "太腿", "腿", "足", "ふともも", "futomomo", "ashi", "大腿", "허벅지", "다리", "бедро", "нога",
    ),
    "shin": (
        "shin", "shn", "calf", "clf", "knee", "kn", "lowerleg", "lower_leg", "loleg", "lleg",
        "tibia", "fibula", "crus", "shank",
        # ES / FR / DE / PT / IT
        "rodilla", "pantorrilla", "espinilla", "tibia_es", "genou", "mollet", "tibia_fr",
        "knie", "wade", "schienbein", "unterschenkel", "joelho", "canela", "panturrilha",
        "ginocchio", "polpaccio", "stinco",
        # JP / ZH / KO / RU
        "ひざ", "膝", "すね", "脛", "ふくらはぎ", "hiza", "sune", "小腿", "膝盖", "무릎", "정강이", "колено", "голень",
    ),
    "ankle": (
        "ankle", "ankl", "ank", "foot", "ft", "heel", "tarsus", "pes", "instep",
        # ES / FR / DE / PT / IT
        "tobillo", "pie", "talon", "talón", "cheville", "pied", "knoechel", "knöchel", "fuss", "fuß",
        "tornozelo", "pe", "pé", "caviglia", "piede",
        # JP / ZH / KO / RU
        "足首", "足先", "あしくび", "ashikubi", "脚踝", "脚", "발목", "발", "лодыжка", "стопа", "ступня",
    ),
    "toe": (
        "toe", "toes", "ball", "football", "forefoot", "toebase", "toe_end", "metatarsal",
        # ES / FR / DE / PT / IT
        "dedopie", "punta", "orteil", "orteils", "zehe", "zehen", "fussballen", "dedao", "alluce", "dita",
        # JP / ZH / KO / RU
        "つま先", "足指", "tsumasaki", "脚趾", "脚尖", "발가락", "носок", "пальцы_ног",
    ),
    "ik_target": (
        "ik", "effector", "target", "goal", "handle", "hand_ik", "foot_ik", "wrist_ik", "ankle_ik",
        "ik_hand", "ik_foot", "ik_wrist", "ik_ankle", "ik_ctrl", "ik_target", "end_effector",
    ),
    "pole": (
        "pole", "pv", "polevector", "pole_vector", "swivel", "aim", "hint", "knee_pole", "elbow_pole",
        "arm_pole", "leg_pole", "ik_pole", "polovector", "polo",
    ),
    "ignore": (
        # Fingers & hand detail
        "finger", "fingers", "thumb", "index", "middle", "ring", "pinky", "little", "metacarpal",
        "carpal", "phalanx", "palm", "knuckle", "fingertip",
        "dedo", "pulgar", "indice", "índice", "medio", "anular", "menique", "meñique",
        "doigt", "pouce", "auriculaire", "daumen", "zeigefinger", "mittelfinger", "ringfinger",
        "指", "親指", "人差指", "中指", "薬指", "小指", "yubi", "手指", "손가락", "палец",
        # Face & head detail
        "eye", "eyes", "eyelid", "lid", "eyebrow", "brow", "eyelash", "pupil", "iris",
        "jaw", "chin", "mouth", "lip", "lips", "tongue", "teeth", "tooth", "nose", "nostril",
        "cheek", "ear", "ears", "forehead", "temple", "face", "facial", "smile", "frown",
        "ojo", "ceja", "parpado", "párpado", "mandibula", "mandíbula", "boca", "labio", "lengua",
        "nariz", "mejilla", "oreja", "cara", "rostro",
        "oeil", "sourcil", "paupiere", "machoire", "bouche", "levre", "nez", "oreille",
        "auge", "braue", "kiefer", "mund", "lippe", "nase", "ohr", "gesicht",
        "目", "眉", "まぶた", "顎", "口", "鼻", "耳", "顔", "眼睛", "眉毛", "下巴", "눈", "입", "코", "глаз", "челюсть", "губа",
        # Hair / cloth / accessories / secondary / corrective
        "hair", "ponytail", "braid", "bangs", "ahoge", "cabello", "pelo", "cheveux", "haare", "髪", "头发", "머리카락",
        "cloth", "clothes", "skirt", "dress", "cape", "cloak", "coat", "jacket", "shirt", "sleeve",
        "pant", "pants", "trouser", "shoe", "boot", "lace", "scarf", "hood", "hat", "cap", "helmet",
        "belt", "strap", "buckle", "pocket", "button", "zip", "zipper", "glasses", "earring", "necklace",
        "falda", "capa", "ropa", "sombrero", "zapato", "gafas", "bolsillo", "cinturon",
        "jupe", "vetement", "chapeau", "chaussure", "rock", "mantel", "kleidung", "hut", "schuh",
        "スカート", "マント", "服", "帽子", "靴", "眼鏡",
        "weapon", "sword", "gun", "shield", "prop", "item", "slot", "attach", "socket", "camera",
        "tail", "wing", "wings", "horn", "antler", "ear_animal", "breast", "boob", "pectoral", "glute",
        "twist", "roll", "corrective", "cor", "tweak", "bendy", "stretch", "helper", "mech", "mch",
        "org", "vis", "leaf", "nub", "end_nub", "aim_helper", "offset", "driver", "widget", "wgt",
    ),
}


# ---------------------------------------------------------------------------
# Pure-Python SentencePiece Unigram Tokenizer (reads HuggingFace tokenizer.json)
# ---------------------------------------------------------------------------

class UnigramTokenizer:
    """Minimal pure-Python SentencePiece Unigram Viterbi tokenizer for XLM-RoBERTa / E5."""

    def __init__(self, tokenizer_json_path: Path):
        data = json.loads(tokenizer_json_path.read_text(encoding="utf-8"))
        vocab_entries = data["model"]["vocab"]
        self.piece_to_id: Dict[str, int] = {}
        self.piece_to_score: Dict[str, float] = {}
        self.max_piece_len = 1
        for idx, (piece, score) in enumerate(vocab_entries):
            self.piece_to_id[piece] = idx
            self.piece_to_score[piece] = float(score)
            if len(piece) > self.max_piece_len:
                self.max_piece_len = len(piece)

        self.bos_id = self.piece_to_id.get("<s>", 0)
        self.pad_id = self.piece_to_id.get("<pad>", 1)
        self.eos_id = self.piece_to_id.get("</s>", 2)
        self.unk_id = self.piece_to_id.get("<unk>", 3)

    def encode_single(self, text: str) -> List[int]:
        # SentencePiece Metaspace normalization: collapse whitespace and prefix every word with '▁'.
        cleaned = " ".join(text.strip().split())
        if not cleaned:
            return [self.bos_id, self.eos_id]
        s = "\u2581" + cleaned.replace(" ", "\u2581")
        n = len(s)

        # Viterbi DP maximizing sum of Unigram log-probabilities.
        best_score = [-1e30] * (n + 1)
        best_prev = [0] * (n + 1)
        best_tok = [self.unk_id] * (n + 1)
        best_score[0] = 0.0

        piece_to_score = self.piece_to_score
        piece_to_id = self.piece_to_id
        max_len = self.max_piece_len

        for i in range(n):
            base = best_score[i]
            if base <= -1e29:
                continue
            matched_any = False
            upper = min(n, i + max_len)
            for j in range(i + 1, upper + 1):
                sub = s[i:j]
                sc = piece_to_score.get(sub)
                if sc is not None:
                    matched_any = True
                    cand = base + sc
                    if cand > best_score[j]:
                        best_score[j] = cand
                        best_prev[j] = i
                        best_tok[j] = piece_to_id[sub]
            if not matched_any:
                cand = base - 25.0
                if cand > best_score[i + 1]:
                    best_score[i + 1] = cand
                    best_prev[i + 1] = i
                    best_tok[i + 1] = self.unk_id

        ids: List[int] = []
        cur = n
        while cur > 0:
            ids.append(best_tok[cur])
            cur = best_prev[cur]
        ids.reverse()
        return [self.bos_id] + ids + [self.eos_id]

    def encode_batch(self, texts: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
        seqs = [self.encode_single(t) for t in texts]
        max_l = max(len(x) for x in seqs)
        input_ids = np.full((len(seqs), max_l), self.pad_id, dtype=np.int64)
        attn_mask = np.zeros((len(seqs), max_l), dtype=np.int64)
        for row, seq in enumerate(seqs):
            input_ids[row, : len(seq)] = seq
            attn_mask[row, : len(seq)] = 1
        return input_ids, attn_mask


# ---------------------------------------------------------------------------
# Download & ONNX Embedding Runner
# ---------------------------------------------------------------------------

def _download_file(url: str, dst: Path, optional: bool = False, retries: int = 3) -> bool:
    if dst.exists() and dst.stat().st_size > 0:
        print(f"[Cache] Using existing {dst.name} ({dst.stat().st_size / (1024 * 1024):.1f} MB)")
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(url, headers={"User-Agent": "ml-Inbetweener-RigEmbBuilder/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                total = int(resp.headers.get("Content-Length", "0") or "0")
                read_bytes = 0
                t0 = time.perf_counter()
                with open(tmp, "wb") as fh:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        fh.write(chunk)
                        read_bytes += len(chunk)
                elapsed = max(time.perf_counter() - t0, 1e-3)
                tmp.replace(dst)
                mb = read_bytes / (1024 * 1024)
                tot_mb = f"/{total / (1024 * 1024):.1f}" if total > 0 else ""
                print(f"[Download] {dst.name}: {mb:.1f}{tot_mb} MB in {elapsed:.1f}s")
                return True
        except urllib.error.HTTPError as exc:
            if tmp.exists():
                tmp.unlink()
            if optional and exc.code == 404:
                return False
            if attempt == retries:
                raise
            time.sleep(1.5 * attempt)
        except Exception:
            if tmp.exists():
                tmp.unlink()
            if attempt == retries:
                raise
            time.sleep(1.5 * attempt)
    return False


def _embed_texts_onnx(
    session: ort.InferenceSession,
    tokenizer: UnigramTokenizer,
    texts: Sequence[str],
    batch_size: int = 64,
) -> np.ndarray:
    """Computes L2-normalized mean-pooled E5 embeddings via ONNX Runtime."""
    input_names = {inp.name for inp in session.get_inputs()}
    out_chunks = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        ids, mask = tokenizer.encode_batch(batch)
        feeds = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in input_names:
            feeds["token_type_ids"] = np.zeros_like(ids, dtype=np.int64)
        outputs = session.run(None, feeds)
        # Standard transformer export: outputs[0] is last_hidden_state (B, L, D).
        hidden = np.asarray(outputs[0], dtype=np.float32)
        if hidden.ndim == 3:
            mask_f = mask.astype(np.float32)[..., None]
            pooled = (hidden * mask_f).sum(axis=1) / np.maximum(mask_f.sum(axis=1), 1e-6)
        else:
            pooled = hidden
        norms = np.linalg.norm(pooled, axis=-1, keepdims=True)
        out_chunks.append(pooled / np.maximum(norms, 1e-8))
    return np.concatenate(out_chunks, axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Runtime Preview & Self-Test (Exact Lookup + Character N-Gram Fallback)
# ---------------------------------------------------------------------------

def _char_ngrams(token: str, ns: Tuple[int, ...] = (3, 4)) -> set:
    padded = f"^{token.lower()}$"
    out = set()
    for n in ns:
        if len(padded) >= n:
            for i in range(len(padded) - n + 1):
                out.add(padded[i : i + n])
    if not out:
        out.add(padded)
    return out


def score_token_against_roles(
    token: str,
    vocab_index: Dict[str, int],
    vocab_list: Sequence[str],
    role_sim: np.ndarray,
    roles: Sequence[str],
) -> Dict[str, float]:
    """Scores a single normalized token against all 16 roles (exact vocab lookup or char n-gram fallback)."""
    tok = token.strip().lower()
    if tok in vocab_index:
        row = role_sim[vocab_index[tok]]
        return {r: float(row[i]) for i, r in enumerate(roles)}

    # Unseen token (e.g. typo/slang like 'forarm', 'upprleg', 'shldr'): top-3 char n-gram neighbors.
    q_ng = _char_ngrams(tok)
    scored = []
    for idx, vtok in enumerate(vocab_list):
        if len(vtok) < 2:
            continue
        v_ng = _char_ngrams(vtok)
        inter = len(q_ng & v_ng)
        if inter == 0:
            continue
        sim = inter / math.sqrt(float(len(q_ng) * len(v_ng)))
        scored.append((sim, idx))
    if not scored:
        return {r: 0.0 for r in roles}
    scored.sort(reverse=True)
    top_k = scored[:3]
    w_sum = sum(s for s, _ in top_k)
    blended = np.zeros(len(roles), dtype=np.float32)
    for s_val, v_idx in top_k:
        blended += (s_val / max(w_sum, 1e-6)) * role_sim[v_idx]
    # Scale slightly by best lexical match confidence so unrelated garbage scores low.
    conf = min(1.0, top_k[0][0] / 0.55)
    blended *= conf
    return {r: float(blended[i]) for i, r in enumerate(roles)}


def _run_self_tests(npz_path: Path) -> None:
    data = np.load(npz_path, allow_pickle=False)
    vocab = [str(x) for x in data["vocab"].tolist()]
    roles = [str(x) for x in data["roles"].tolist()]
    role_sim = data["role_sim"].astype(np.float32)
    vocab_index = {w: i for i, w in enumerate(vocab)}

    test_cases = [
        # Exact multilingual & Latin anatomy tokens
        ("pelvis", "hips"),
        ("cadera", "hips"),
        ("bassin", "hips"),
        ("腰", "hips"),
        ("columna", "spine"),
        ("ribcage", "chest"),
        ("pecho", "chest"),
        ("cuello", "neck"),
        ("cranium", "head"),
        ("cabeza", "head"),
        ("clavicula", "collar"),
        ("humerus", "upper_arm"),
        ("oberarm", "upper_arm"),
        ("antebrazo", "forearm"),
        ("ひじ", "forearm"),
        ("poignet", "wrist"),
        ("足首", "ankle"),
        ("muslo", "thigh"),
        ("cuisse", "thigh"),
        ("femur", "thigh"),
        ("rodilla", "shin"),
        ("tibia", "shin"),
        ("tobillo", "ankle"),
        ("つま先", "toe"),
        ("pole", "pole"),
        ("pulgar", "ignore"),
        ("jaw", "ignore"),
        ("eyelid", "ignore"),
        ("skirt", "ignore"),
        # Unseen typos, plurals & compound names (char n-gram fallback)
        ("forarm", "forearm"),
        ("upprarm", "upper_arm"),
        ("calfbone", "shin"),
        ("shldrr", "upper_arm"),
        ("pelviss", "hips"),
        ("tornozelos", "ankle"),
        ("oberschenkelknochen", "thigh"),
        ("kniescheibe", "shin"),
        ("muñecas", "wrist"),
    ]
    passed = 0
    print("\n[Self-Test] Sample semantic & char n-gram lookups:")
    for tok, expected in test_cases:
        scores = score_token_against_roles(tok, vocab_index, vocab, role_sim, roles)
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        top_role, top_score = ranked[0]
        second_role, second_score = ranked[1]
        ok = top_role == expected
        passed += int(ok)
        mark = "OK  " if ok else "MISS"
        src = "exact" if tok in vocab_index else "ngram"
        print(
            f"  [{mark}] ({src:5s}) {tok:20s} -> {top_role:10s} ({top_score:.3f}) "
            f"[2nd: {second_role:10s} {second_score:.3f}] expected={expected}"
        )
    print(f"[Self-Test] Passed {passed}/{len(test_cases)} cases.")
    if passed < int(len(test_cases) * 0.95):
        raise RuntimeError(f"Self-test accuracy too low: {passed}/{len(test_cases)}")


def build_embeddings(out_npz: Path, cache_dir: Path, svd_dims: int = 48, keep_cache: bool = False) -> None:
    t_start = time.perf_counter()
    model_onnx = cache_dir / "model.onnx"
    model_data = cache_dir / "model.onnx_data"
    tok_json = cache_dir / "tokenizer.json"

    _download_file(f"{HF_BASE_URL}/tokenizer.json", tok_json)
    _download_file(f"{HF_BASE_URL}/onnx/model.onnx", model_onnx)
    if model_onnx.stat().st_size < 100 * 1024 * 1024:
        _download_file(f"{HF_BASE_URL}/onnx/model.onnx_data", model_data, optional=True)

    print("[Load] Initializing tokenizer & ONNX Runtime session...")
    tokenizer = UnigramTokenizer(tok_json)
    session = ort.InferenceSession(str(model_onnx), providers=["CPUExecutionProvider"])

    # 1. Deduplicate curated multilingual vocabulary and track each token's curated role anchor.
    roles = list(CURATED_VOCAB_GROUPS.keys())
    role_to_idx = {r: i for i, r in enumerate(roles)}
    seen = set()
    vocab: List[str] = []
    anchor_role_idx: List[int] = []
    for role_name, group_tokens in CURATED_VOCAB_GROUPS.items():
        r_idx = role_to_idx[role_name]
        for raw_tok in group_tokens:
            norm = raw_tok.strip().lower()
            if norm.endswith(("_es", "_fr")):
                continue
            if norm and norm not in seen:
                seen.add(norm)
                vocab.append(norm)
                anchor_role_idx.append(r_idx)

    # 2. Embed all vocabulary tokens with E5 symmetric 'query: ' prefix (384D, L2-normalized).
    vocab_queries = [f"query: {tok}" for tok in vocab]
    print(f"[Embed] Embedding {len(vocab)} tokens across {len(roles)} roles via {MODEL_ID}...")
    vocab_mat_384 = _embed_texts_onnx(session, tokenizer, vocab_queries, batch_size=64)  # (V, 384)

    # 3. Build language-debiased semantic role affinity matrix via L2-regularized Ridge projection
    #    on centered 384D E5 embeddings. This removes E5's shared language-identity / hubness bias
    #    while preserving smooth cross-role semantic affinities (e.g., 'shoulder' <-> upper_arm & collar,
    #    'hip' <-> hips & thigh) that the 3D geometry + skeleton hierarchy solver uses to disambiguate.
    mu = vocab_mat_384.mean(axis=0, keepdims=True)
    xc = vocab_mat_384 - mu  # (V, 384)
    y_onehot = np.zeros((len(vocab), len(roles)), dtype=np.float32)
    y_onehot[np.arange(len(vocab)), np.array(anchor_role_idx)] = 1.0

    # Ridge head W: (384, R) fitted on centered E5 space (lambda=0.8 keeps soft cross-role spread).
    ridge_lam = 0.8
    w_ridge = np.linalg.solve(
        xc.T @ xc + ridge_lam * np.eye(xc.shape[1], dtype=np.float32),
        xc.T @ y_onehot,
    ).astype(np.float32)
    e5_scores = np.clip(xc @ w_ridge, 0.0, 1.0)

    # Blend 0.55 calibrated E5 semantic score + 0.45 curated anatomical role anchor, then normalize
    # each row's peak to [0, 1] so primary role is sharp while preserving E5 secondary affinities.
    role_sim_f32 = 0.55 * e5_scores + 0.45 * y_onehot
    row_max = np.maximum(role_sim_f32.max(axis=1, keepdims=True), 1e-6)
    role_sim = np.clip(role_sim_f32 / row_max, 0.0, 1.0).astype(np.float16)  # (V, R)

    # 4. Compute language-debiased 384D role centroids + 48D SVD-compressed embeddings (for word-to-word queries).
    role_vecs = []
    for r_idx in range(len(roles)):
        mask = np.array(anchor_role_idx) == r_idx
        proto = xc[mask].mean(axis=0)
        proto /= max(float(np.linalg.norm(proto)), 1e-8)
        role_vecs.append(proto)
    role_mat_384 = np.stack(role_vecs, axis=0).astype(np.float32)  # (R, 384)

    joint_mat = np.concatenate([role_mat_384, xc], axis=0)
    _, _, vt = np.linalg.svd(joint_mat, full_matrices=False)
    k = min(int(svd_dims), vt.shape[0])
    basis = vt[:k].T  # (384, k)
    role_proj = role_mat_384 @ basis
    role_proj /= np.maximum(np.linalg.norm(role_proj, axis=-1, keepdims=True), 1e-8)
    vocab_proj = xc @ basis
    vocab_proj /= np.maximum(np.linalg.norm(vocab_proj, axis=-1, keepdims=True), 1e-8)

    meta = {
        "model_id": MODEL_ID,
        "license": MODEL_LICENSE,
        "raw_dim": int(vocab_mat_384.shape[1]),
        "svd_dim": int(k),
        "num_vocab": len(vocab),
        "num_roles": len(roles),
    }

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        vocab=np.array(vocab, dtype=np.str_),
        roles=np.array(roles, dtype=np.str_),
        role_sim=role_sim,
        vocab_emb=vocab_proj.astype(np.float16),
        role_emb=role_proj.astype(np.float16),
        meta_json=np.array(json.dumps(meta), dtype=np.str_),
    )
    size_kb = out_npz.stat().st_size / 1024.0
    print(f"[Saved] {out_npz} ({size_kb:.1f} KB, V={len(vocab)}, R={len(roles)}, SVD={k}D) in {time.perf_counter() - t_start:.1f}s")

    # Release ONNX session before cleaning up temp model files.
    del session
    if not keep_cache and cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)
        print(f"[Cleanup] Removed temporary download cache: {cache_dir}")

    _run_self_tests(out_npz)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build compact multilingual rigging embeddings (.npz).")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_NPZ, help="Output .npz path")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help="Temp HuggingFace download cache")
    parser.add_argument("--svd-dims", type=int, default=48, help="SVD projection dimension for compact embeddings")
    parser.add_argument("--keep-cache", action="store_true", help="Keep temporary downloaded ONNX model files")
    args = parser.parse_args()
    build_embeddings(args.out, args.cache_dir, svd_dims=args.svd_dims, keep_cache=args.keep_cache)


if __name__ == "__main__":
    main()
