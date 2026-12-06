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
import re
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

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
        "sacrum", "sacral", "ilium", "iliac", "ischium", "pubis", "coccyx", "coxis", "coccygeal",
        "acetabulum", "acetabulofemoral", "waist_root", "butt", "seat", "lowertorso", "lower_torso",
        # ES / FR / DE / PT / IT
        "cadera", "caderas", "cóccix", "sacro", "bassin", "hanche", "hanches",
        "becken", "huefte", "hüfte", "steißbein", "quadril", "quadris", "bacino", "anca",
        # NL / PL / TR / SV / DA / NO / CS / UK / ID / VI / FI / AR / EL / RO
        "heup", "heupen", "bekken", "biodro", "biodra", "miednica", "kalça", "kalca",
        "höft", "hoft", "hofte", "bäcken", "bækken", "pánev", "kyčel", "таз", "стегна",
        "pinggul", "panggul", "hông", "lantio", "حوض", "λεκάνη", "șold", "bazin",
        # JP (Kanji/Kana + Romaji) / ZH / KO / RU
        "腰", "骨盤", "センター", "グルーブ", "下半身", "koshi", "kotsuban", "盆骨", "臀部", "골반", "엉덩이", "бедра",
    ),
    "spine": (
        "spine", "spn", "lumbar", "waist", "abdomen", "abdomenlower", "abdomenupper", "abdominal",
        "belly", "midback", "lowerback", "back", "torso_lower", "vertebra", "vertebrae", "vertebral",
        "stomach", "gut",
        # ES / FR / DE / PT / IT
        "columna", "espina", "espalda", "cintura", "colonne", "dos", "taille", "ventre",
        "wirbelsaeule", "wirbelsäule", "ruecken", "rücken", "lende", "bauch",
        "coluna", "espinha", "costas", "schiena", "vita",
        # NL / PL / TR / SV / DA / NO / CS / UK / ID / VI / FI / AR / EL / RO
        "wervelkolom", "rug", "buik", "kręgosłup", "kregoslup", "plecy", "talia",
        "omurga", "sırt", "sirt", "bel", "ryggrad", "rygg", "ryg", "midja",
        "páteř", "pater", "záda", "zada", "хребет", "спина",
        "punggung", "tulang_belakang", "lưng", "xương_sống", "selkäranka", "selkä",
        "عمود", "ظهر", "σπονδυλική", "πλάτη", "coloana", "spate",
        # JP / ZH / KO / RU
        "背骨", "脊椎", "上半身", "せぼね", "sebone", "脊柱", "腰椎", "척추", "허리", "позвоночник", "талия",
    ),
    "chest": (
        "chest", "chst", "chestlower", "chestupper", "ribcage", "rib", "ribs", "thorax", "thoracic",
        "sternum", "manubrium", "xiphoid", "torso", "upperchest", "upper_torso", "uppertorso",
        "upperback", "bust", "pec_root",
        # ES / FR / DE / PT / IT
        "pecho", "torax", "tórax", "esternon", "esternón", "costillas", "poitrine", "torse", "cage",
        "brust", "brustkorb", "brustbein", "oberkoerper", "oberkörper", "peito", "petto", "torace",
        # NL / PL / TR / SV / DA / NO / CS / UK / ID / VI / FI / AR / EL / RO
        "borst", "borstkas", "klatka", "pierś", "göğüs", "gogus", "bröst", "bryst", "bringa",
        "hrudník", "hrudnik", "груди", "грудна", "dada", "ngực", "rinta", "rintakehä",
        "صدر", "στήθος", "στέρνο", "piept", "torace",
        # JP / ZH / KO / RU
        "胸", "胸部", "上半身2", "mune", "胸腔", "가슴", "흉부", "грудь", "грудная", "торс",
    ),
    "neck": (
        "neck", "necklower", "neckupper", "nck", "nk", "cervical", "throat", "nape", "atlas",
        # ES / FR / DE / PT / IT
        "cuello", "cervicales", "garganta", "cou", "nuque", "hals", "nacken", "pescoco", "pescoço", "collo",
        # NL / PL / TR / SV / DA / NO / CS / UK / ID / VI / FI / AR / EL / RO
        "nek", "szyja", "boyun", "nacke", "krk", "шия", "leher", "cổ", "kaula",
        "رقبة", "عنق", "λαιμός", "λαιμό", "gât",
        # JP / ZH / KO / RU
        "首", "くび", "kubi", "脖子", "颈部", "목", "шея",
    ),
    "head": (
        "head", "hd", "skull", "cranium", "cranial", "occiput", "occipital", "calvaria", "crown", "noggin",
        # ES / FR / DE / PT / IT
        "cabeza", "craneo", "cráneo", "tete", "tête", "crane", "kopf", "schaedel", "schädel",
        "cabeca", "cabeça", "testa", "capo",
        # NL / PL / TR / SV / DA / NO / CS / UK / ID / VI / FI / AR / EL / RO
        "hoofd", "schedel", "głowa", "glowa", "czaszka", "baş", "kafa", "kafatası",
        "huvud", "hoved", "skalle", "hlava", "lebka", "голова", "череп",
        "kepala", "tengkorak", "đầu", "pää", "kallo", "رأس", "الرأس", "κεφάλι", "κρανίο", "cap",
        # JP / ZH / KO / RU
        "頭", "あたま", "atama", "头", "头部", "머리",
    ),
    "collar": (
        "collar", "collarbone", "clavicle", "clavicular", "clav", "scapula", "scapular",
        "acromion", "coracoid", "shoulder_blade", "shldr_blade",
        # ES / FR / DE / PT / IT
        "clavicula", "clavícula", "omoplato", "omóplato", "escapula", "escápula",
        "clavicule", "omoplate", "schluesselbein", "schlüsselbein", "schulterblatt", "kragen",
        # NL / PL / TR / SV / DA / NO / CS / UK / ID / VI / FI / AR / EL / RO
        "sleutelbeen", "schouderblad", "obojczyk", "łopatka", "lopatka", "köprücük", "kürek",
        "nyckelben", "skulderblad", "nøgleben", "klíční", "ключиця", "лопатка",
        "selangka", "xương_đòn", "solisluu", "lapaluu", "ترقوة", "κλείδα", "ωμοπλάτη", "claviculă",
        # JP / ZH / KO / RU
        "鎖骨", "肩甲骨", "肩", "sakotsu", "kata", "锁骨", "쇄골", "어깨뼈", "ключица",
    ),
    "upper_arm": (
        "upperarm", "upper_arm", "uparm", "uarm", "shoulder", "shldr", "shld", "shldrbend", "shldrtwist",
        "humerus", "humeral", "brachium", "brachial", "bicep", "biceps", "tricep", "triceps",
        "arm", "deltoid_arm",
        # ES / FR / DE / PT / IT
        "hombro", "brazo", "humero", "húmero", "epaule", "épaule", "bras",
        "oberarm", "schulter", "braco", "braço", "ombro", "braccio", "spalla",
        # NL / PL / TR / SV / DA / NO / CS / UK / ID / VI / FI / AR / EL / RO
        "schouder", "bovenarm", "ramię", "ramie", "bark", "omuz", "kol", "axel", "skulder",
        "överarm", "overarm", "rameno", "paže", "плече", "рука",
        "bahu", "lengan", "vai", "cánh_tay", "olkapää", "olkavarsi", "كتف", "ذراع",
        "ώμος", "βραχίονας", "umăr", "braț",
        # JP / ZH / KO / RU
        "腕", "上腕", "うで", "ude", "jouwan", "手臂", "上臂", "팔", "상완", "плечо",
    ),
    "forearm": (
        "forearm", "fore_arm", "forearmbend", "lowerarm", "lower_arm", "loarm", "larm", "elbow", "elbw",
        "ulna", "ulnar", "radius", "radial", "olecranon", "antebrachial", "brachioradialis",
        # ES / FR / DE / PT / IT
        "antebrazo", "codo", "cubito", "cúbito", "avantbras", "avant_bras", "coude",
        "unterarm", "ellbogen", "ellenbogen", "antebraco", "antebraço", "cotovelo", "avambraccio", "gomito",
        # NL / PL / TR / SV / DA / NO / CS / UK / ID / VI / FI / AR / EL / RO
        "onderarm", "elleboog", "przedramię", "przedramie", "łokieć", "lokiec", "dirsek", "önkol",
        "underarm", "armbåge", "albue", "předloktí", "loket", "передпліччя", "лікоть",
        "siku", "lengan_bawah", "khuỷu", "cẳng_tay", "kyynärpää", "kyynärvarsi",
        "مرفق", "كوع", "ساعد", "αγκώνας", "πήχης", "antebraț", "cot",
        # JP / ZH / KO / RU
        "ひじ", "肘", "前腕", "hiji", "zenwan", "前臂", "手肘", "팔꿈치", "전완", "предплечье", "локоть",
    ),
    "wrist": (
        "wrist", "wrst", "wrs", "hand", "hnd", "palm_root", "carpus", "manus",
        # ES / FR / DE / PT / IT
        "muneca", "muñeca", "mano", "poignet", "main", "handgelenk", "punho", "mao", "mão", "polso",
        # NL / PL / TR / SV / DA / NO / CS / UK / ID / VI / FI / AR / EL / RO
        "pols", "handen", "nadgarstek", "dłoń", "dlon", "ręka", "reka", "bilek", "el",
        "handled", "håndledd", "hånd", "zápěstí", "ruka", "зап'ястя", "долоня",
        "pergelangan", "tangan", "cổ_tay", "bàn_tay", "ranne", "käsi",
        "معصم", "يد", "καρπός", "χέρι", "încheietură", "mână",
        # JP / ZH / KO / RU
        "手首", "手", "てくび", "tekubi", "te", "手腕", "손목", "손", "запястье", "кисть",
    ),
    "thigh": (
        "thigh", "thighbend", "thgh", "upperleg", "upper_leg", "upleg", "uleg",
        "femur", "femoral", "trochanter", "leg", "quad", "quads", "quadriceps", "hamstring",
        # ES / FR / DE / PT / IT
        "muslo", "pierna", "fémur", "femur_es", "cuisse", "jambe", "oberschenkel", "schenkel", "bein",
        "coxa", "perna", "coscia", "gamba",
        # NL / PL / TR / SV / DA / NO / CS / UK / ID / VI / FI / AR / EL / RO
        "dij", "dijbeen", "bovenbeen", "udo", "uyluk", "bacak", "lår", "laar",
        "stehno", "стегно", "paha", "đùi", "reisi", "فخذ", "μηρός", "μηρό", "coapsă",
        # JP / ZH / KO / RU
        "太もも", "太腿", "腿", "足", "ふともも", "futomomo", "ashi", "大腿", "허벅지", "다리", "бедро", "нога",
    ),
    "shin": (
        "shin", "shn", "calf", "clf", "knee", "kn", "kneecap", "patella", "patellar",
        "lowerleg", "lower_leg", "loleg", "lleg", "tibia", "tibial", "fibula", "fibular", "crus", "shank",
        # ES / FR / DE / PT / IT
        "rodilla", "rotula", "rótula", "pantorrilla", "espinilla", "perone", "peroné", "tibia_es",
        "genou", "rotule", "mollet", "tibia_fr", "knie", "kniescheibe", "wade", "schienbein", "unterschenkel",
        "joelho", "canela", "panturrilha", "ginocchio", "polpaccio", "stinco",
        # NL / PL / TR / SV / DA / NO / CS / UK / ID / VI / FI / AR / EL / RO
        "scheenbeen", "kuit", "onderbeen", "kolano", "łydka", "lydka", "piszczel",
        "diz", "baldır", "kaval", "knä", "knæ", "kne", "vad", "smalben",
        "koleno", "lýtko", "holeň", "коліно", "гомілка", "литка",
        "lutut", "betis", "tulang_kering", "đầu_gối", "cẳng_chân", "polvi", "sääri", "pohje",
        "ركبة", "ساق", "γόνατο", "κνήμη", "genunchi", "gambă",
        # JP / ZH / KO / RU
        "ひざ", "膝", "すね", "脛", "ふくらはぎ", "hiza", "sune", "小腿", "膝盖", "무릎", "정강이", "종아리", "колено", "голень",
    ),
    "ankle": (
        "ankle", "ankl", "ank", "foot", "ft", "heel", "tarsus", "tarsal", "calcaneus", "talus",
        "malleolus", "pes", "instep", "hindfoot",
        # ES / FR / DE / PT / IT
        "tobillo", "pie", "talon", "talón", "cheville", "pied", "knoechel", "knöchel", "fuss", "fuß", "ferse",
        "tornozelo", "pe", "pé", "calcanhar", "caviglia", "piede", "tallone",
        # NL / PL / TR / SV / DA / NO / CS / UK / ID / VI / FI / AR / EL / RO
        "enkel", "voet", "voeten", "hiel", "kostka", "stopa", "pięta", "pieta",
        "ayak", "topuk", "ankel", "vrist", "fot", "fod", "häl", "hæl",
        "kotník", "noha", "chodidlo", "pata", "щиколотка", "стопа", "п'ята",
        "kaki", "tumit", "mắt_cá", "bàn_chân", "gót", "nilkka", "jalka", "kantapää",
        "كاحل", "قدم", "القدم", "كعب", "αστράγαλος", "πόδι", "φτέρνα", "gleznă", "picior",
        # JP / ZH / KO / RU
        "足首", "足先", "かかと", "踵", "あしくび", "ashikubi", "脚踝", "脚", "발목", "발", "лодыжка", "ступня",
    ),
    "toe": (
        "toe", "toes", "ball", "football", "forefoot", "toebase", "toe_end",
        "metatarsal", "metatarsals", "hallux",
        # ES / FR / DE / PT / IT
        "dedopie", "punta", "orteil", "orteils", "zehe", "zehen", "fussballen", "dedao", "alluce", "dita",
        # NL / PL / TR / SV / DA / NO / CS / UK / ID / VI / FI / AR / EL / RO
        "teen", "tenen", "palce", "parmak", "tå", "tær", "prst", "jari_kaki", "ngón_chân", "varvas",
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
    progress_label: str = "",
) -> np.ndarray:
    """Computes L2-normalized mean-pooled E5 embeddings via ONNX Runtime."""
    if not texts:
        return np.zeros((0, 384), dtype=np.float32)
    input_names = {inp.name for inp in session.get_inputs()}
    # Sort by character length so batches have minimal padding overhead, then restore order.
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    sorted_texts = [texts[i] for i in order]
    out_chunks = []
    t0 = time.perf_counter()
    next_log = 10000
    for start in range(0, len(sorted_texts), batch_size):
        batch = sorted_texts[start : start + batch_size]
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
        done = start + len(batch)
        if progress_label and done >= next_log and done < len(sorted_texts):
            elapsed = max(time.perf_counter() - t0, 1e-3)
            rate = done / elapsed
            eta = (len(sorted_texts) - done) / max(rate, 1e-3)
            print(f"  [{progress_label}] {done}/{len(sorted_texts)} ({rate:.0f} w/s, ETA {eta:.0f}s)")
            next_log += 10000
    merged = np.concatenate(out_chunks, axis=0).astype(np.float32)
    restored = np.empty_like(merged)
    restored[np.array(order, dtype=np.int64)] = merged
    return restored


_CJK_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]")
_ALPHA_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)

# Pure single-concept multilingual seed clusters for high-precision E5 tokenizer harvesting.
# Splitting roles into pure concepts (e.g. 'knee' vs 'calf', 'head' vs 'skull') and omitting
# short orthographic-collision seeds ('rib', 'pie', 'clav', 'arm') + 'collar' (key/keyboard roots)
# lets multi-seed consensus harvest genuine translations across ~100 languages with near-zero noise.
_HARVEST_SUB_CONCEPTS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("hips",      ("pelvis", "pelvic", "bassin", "becken", "bacino", "bekken", "miednica", "pánev", "骨盤", "盆骨", "골반", "таз")),
    ("hips",      ("hips", "cadera", "caderas", "hanche", "hanches", "hüfte", "quadril", "quadris", "heup", "biodro", "kalça", "höft", "腰", "엉덩이", "бедра")),
    ("spine",     ("spine", "vertebra", "columna", "espina", "colonne", "wirbelsäule", "coluna", "espinha", "wervelkolom", "kręgosłup", "omurga", "ryggrad", "páteř", "背骨", "脊椎", "脊柱", "척추", "позвоночник")),
    ("spine",     ("espalda", "rücken", "costas", "schiena", "plecy", "sırt", "punggung", "selkä", "спина")),
    ("spine",     ("waist", "cintura", "taille", "talia", "midja", "허리", "талия")),
    ("spine",     ("abdomen", "belly", "stomach", "ventre", "bauch", "buik")),
    ("chest",     ("chest", "thorax", "pecho", "tórax", "poitrine", "brust", "peito", "petto", "torace", "borst", "göğüs", "bröst", "hrudník", "胸", "胸部", "가슴", "грудь")),
    ("neck",      ("neck", "throat", "cuello", "hals", "nacken", "pescoço", "collo", "nek", "szyja", "boyun", "leher", "kaula", "首", "脖子", "목", "шея")),
    ("head",      ("head", "cabeza", "tête", "kopf", "cabeça", "testa", "hoofd", "głowa", "huvud", "hoved", "hlava", "kepala", "頭", "头", "头部", "머리", "голова")),
    ("head",      ("skull", "cranium", "cráneo", "schädel", "schedel", "czaszka", "skalle", "lebka", "череп")),
    ("upper_arm", ("shoulder", "hombro", "épaule", "schulter", "ombro", "spalla", "schouder", "omuz", "skulder", "olkapää", "肩", "плечо")),
    ("upper_arm", ("upperarm", "brazo", "bras", "oberarm", "braço", "braccio", "bovenarm", "lengan", "腕", "上腕", "手臂", "上臂", "팔", "рука")),
    ("forearm",   ("elbow", "codo", "coude", "ellbogen", "ellenbogen", "cotovelo", "gomito", "elleboog", "łokieć", "dirsek", "albue", "loket", "ひじ", "肘", "手肘", "팔꿈치", "локоть")),
    ("forearm",   ("forearm", "antebrazo", "unterarm", "antebraço", "avambraccio", "onderarm", "przedramię", "předloktí", "前腕", "前臂", "предплечье")),
    ("wrist",     ("wrist", "muñeca", "poignet", "handgelenk", "punho", "polso", "nadgarstek", "bilek", "handled", "zápěstí", "手首", "手腕", "손목", "запястье")),
    ("wrist",     ("hand", "mano", "main", "mão", "handen", "dłoń", "ręka", "hånd", "tangan", "käsi", "mână", "手", "손", "кисть")),
    ("thigh",     ("thigh", "femur", "muslo", "cuisse", "oberschenkel", "coxa", "coscia", "dijbeen", "uyluk", "stehno", "paha", "reisi", "太もも", "太腿", "大腿", "허벅지", "бедро")),
    ("shin",      ("knee", "rodilla", "genou", "knie", "joelho", "ginocchio", "kolano", "knä", "knæ", "koleno", "lutut", "polvi", "ひざ", "膝", "膝盖", "무릎", "колено")),
    ("shin",      ("shin", "calf", "tibia", "pantorrilla", "mollet", "wade", "schienbein", "panturrilha", "polpaccio", "scheenbeen", "łydka", "baldır", "lýtko", "すね", "脛", "ふくらはぎ", "小腿", "종아리", "голень")),
    ("ankle",     ("ankle", "tobillo", "cheville", "knöchel", "tornozelo", "caviglia", "enkel", "kostka", "ankel", "kotník", "nilkka", "足首", "脚踝", "발목", "лодыжка", "щиколотка")),
    ("ankle",     ("foot", "pied", "fuß", "piede", "voet", "stopa", "ayak", "fot", "noha", "kaki", "jalka", "القدم", "足", "脚", "발", "стопа")),
    ("ankle",     ("heel", "talón", "talon", "ferse", "calcanhar", "tallone", "hiel", "pięta", "topuk", "tumit", "かかと", "踵", "脚跟", "뒤꿈치", "пятка")),
    ("toe",       ("toes", "orteil", "orteils", "zehe", "zehen", "tenen", "palce", "varvas", "つま先", "足指", "脚趾", "발가락")),
)


def _extract_tokenizer_candidates(tok_json: Path, exclude: Set[str]) -> List[str]:
    """Extracts clean whole-word multilingual candidate tokens from E5's SentencePiece vocab."""
    raw = json.loads(tok_json.read_text(encoding="utf-8"))
    vocab_entries = raw["model"]["vocab"]
    seen = set(exclude)
    candidates: List[str] = []
    for piece, _score in vocab_entries:
        if not piece.startswith("\u2581"):
            continue
        word = piece[1:].strip().lower()
        if not word or word in seen:
            continue
        if not _ALPHA_WORD_RE.fullmatch(word):
            continue
        min_len = 2 if _CJK_RE.search(word) else 3
        if len(word) < min_len or len(word) > 24:
            continue
        seen.add(word)
        candidates.append(word)
    return candidates


def _harvest_e5_vocabulary(
    session: ort.InferenceSession,
    tokenizer: UnigramTokenizer,
    tok_json: Path,
    curated_vocab: Sequence[str],
    curated_mat_384: np.ndarray,
    anchor_role_idx: np.ndarray,
    roles: Sequence[str],
    min_proto_sim: float = 0.53,
    min_margin: float = 0.08,
    min_kth_seed_sim: float = 0.40,
    min_ignore_margin: float = 0.05,
    max_per_role: int = 120,
    harvest_peak_scale: float = 0.85,
) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Harvests high-confidence unseen multilingual anatomy words from E5's 250k tokenizer vocab.

    Uses global-mean centered E5 vectors, pure single-concept multilingual prototypes, and
    4-seed cross-lingual consensus (requiring >= 4 distinct seed languages to agree) to eliminate
    orthographic single-word collisions while capturing rare-language translations & inflections.
    """
    candidates = _extract_tokenizer_candidates(tok_json, set(curated_vocab))
    if not candidates:
        return [], np.zeros((0, len(roles)), dtype=np.float16), np.zeros((0, 384), dtype=np.float32)

    t0 = time.perf_counter()
    print(f"[Harvest] Scoring {len(candidates)} whole-word candidates from E5 tokenizer...")
    cand_queries = [f"query: {w}" for w in candidates]
    cand_mat_384 = _embed_texts_onnx(
        session, tokenizer, cand_queries, batch_size=256, progress_label="Harvest"
    )
    print(f"[Harvest] Embedded {len(candidates)} candidates in {time.perf_counter() - t0:.1f}s")

    # Center against E5's global vocabulary mean to remove anisotropy/hubness before cosine matching.
    global_mu = cand_mat_384.mean(axis=0, keepdims=True)
    cand_c = cand_mat_384 - global_mu
    cand_c /= np.maximum(np.linalg.norm(cand_c, axis=-1, keepdims=True), 1e-8)
    cur_c = curated_mat_384 - global_mu
    cur_c /= np.maximum(np.linalg.norm(cur_c, axis=-1, keepdims=True), 1e-8)

    num_cand = len(candidates)
    num_roles = len(roles)
    role_to_idx = {r: i for i, r in enumerate(roles)}
    vocab_to_idx = {w: i for i, w in enumerate(curated_vocab)}

    # Build pure single-concept prototypes and seed matrices.
    c_protos: List[np.ndarray] = []
    c_role_ids: List[int] = []
    c_seed_mats: List[np.ndarray] = []
    for r_name, seed_words in _HARVEST_SUB_CONCEPTS:
        r_i = role_to_idx[r_name]
        idxs = [vocab_to_idx[w] for w in seed_words if w in vocab_to_idx]
        if len(idxs) < 3:
            continue
        sm = cur_c[idxs]
        proto = sm.mean(axis=0)
        proto /= max(float(np.linalg.norm(proto)), 1e-8)
        c_protos.append(proto)
        c_role_ids.append(r_i)
        c_seed_mats.append(sm)
    proto_mat = np.stack(c_protos, axis=0)  # (C, 384)

    # Ignore-class top-3 similarity guard (keeps finger/face/clothing terms out of anatomical roles).
    ign_mat = cur_c[anchor_role_idx == role_to_idx["ignore"]]
    ign_top3 = np.zeros(num_cand, dtype=np.float32)
    chunk = 8192
    for start in range(0, num_cand, chunk):
        end = min(start + chunk, num_cand)
        im = cand_c[start:end] @ ign_mat.T
        k_ign = min(3, im.shape[1])
        ign_top3[start:end] = np.partition(im, -k_ign, axis=1)[:, -k_ign:].mean(axis=1)

    # Compute per-role best centered sub-concept cosine across all candidates.
    csims = cand_c @ proto_mat.T  # (N, C)
    role_best = np.full((num_cand, num_roles), -1.0, dtype=np.float32)
    role_best_c = np.full((num_cand, num_roles), -1, dtype=np.int64)
    active_roles = sorted(set(c_role_ids))
    for r_i in active_roles:
        cids = [ci for ci, cri in enumerate(c_role_ids) if cri == r_i]
        sub = csims[:, cids]
        arg = np.argmax(sub, axis=1)
        role_best[:, r_i] = sub[np.arange(num_cand), arg]
        role_best_c[:, r_i] = np.array(cids, dtype=np.int64)[arg]

    order = np.argsort(-role_best, axis=1)
    rows = np.arange(num_cand)
    top1_i = order[:, 0]
    top1_s = role_best[rows, top1_i]
    top2_s = role_best[rows, order[:, 1]]
    top1_cid = role_best_c[rows, top1_i]

    # Multi-seed consensus: require the 5th-best seed in the winning cluster to exceed threshold.
    kth_seed_sim = np.zeros(num_cand, dtype=np.float32)
    for ci, sm in enumerate(c_seed_mats):
        sel = np.where((top1_cid == ci) & (top1_s >= min_proto_sim))[0]
        if len(sel) == 0:
            continue
        k = min(5, len(sm))
        sims_sm = cand_c[sel] @ sm.T
        kth_seed_sim[sel] = np.partition(sims_sm, -k, axis=1)[:, -k]

    selected_indices: List[int] = []
    print("[Harvest] Per-role harvested word summary:")
    for r_i in active_roles:
        role_name = roles[r_i]
        mask = (
            (top1_i == r_i)
            & (top1_s >= min_proto_sim)
            & ((top1_s - top2_s) >= min_margin)
            & (kth_seed_sim >= min_kth_seed_sim)
            & (top1_s > ign_top3 + min_ignore_margin)
        )
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            print(f"  {role_name:10s}:    0")
            continue
        idxs = idxs[np.argsort(-top1_s[idxs])][:max_per_role]
        selected_indices.extend(int(i) for i in idxs)
        sample_words = ", ".join(candidates[int(i)] for i in idxs[:10])
        print(f"  {role_name:10s}: {len(idxs):4d}  (top: {sample_words})")

    if not selected_indices:
        return [], np.zeros((0, num_roles), dtype=np.float16), np.zeros((0, 384), dtype=np.float32)

    sel = np.array(selected_indices, dtype=np.int64)
    harv_words = [candidates[int(i)] for i in sel]
    harv_mat_384 = cand_mat_384[sel]
    # Keep positive soft cross-role affinities scaled so harvested peak is 0.85 (curated anchors = 1.0).
    harv_raw = np.clip(role_best[sel], 0.0, 1.0)
    harv_peak = np.maximum(harv_raw.max(axis=1, keepdims=True), 1e-6)
    harv_role_sim = np.clip((harv_raw / harv_peak) * float(harvest_peak_scale), 0.0, 1.0).astype(
        np.float16
    )
    print(f"[Harvest] Kept {len(harv_words)} unseen multilingual words across {len(active_roles)} anatomical roles.")
    return harv_words, harv_role_sim, harv_mat_384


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
        # Expanded osteology, 25+ languages, and E5-harvested unseen languages
        ("coxis", "hips"),
        ("coccyx", "hips"),
        ("acetabulofemoral", "hips"),
        ("patella", "shin"),
        ("trochanter", "thigh"),
        ("olecranon", "forearm"),
        ("elleboog", "forearm"),
        ("schouder", "upper_arm"),
        ("kolano", "shin"),
        ("biodro", "hips"),
        ("kalça", "hips"),
        ("omuz", "upper_arm"),
        ("kepala", "head"),
        ("punggung", "spine"),
        ("knä", "shin"),
        ("kamay", "wrist"),
        ("mkono", "wrist"),
        ("главата", "head"),
        ("piedi", "ankle"),
        ("brazos", "upper_arm"),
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
    # Guard against orthographic false positives in harvested vocab.
    forbidden = ("schnee", "клавиатур", "riba", "риби", "piece", "banana", "theresa", "pusat", "brass", "mann")
    leaked = [w for w in forbidden if w in vocab_index]
    if leaked:
        raise RuntimeError(f"False-positive words leaked into harvested vocab: {leaked}")
    print(f"[Self-Test] Passed {passed}/{len(test_cases)} cases (0/{len(forbidden)} false positives leaked).")
    if passed < int(len(test_cases) * 0.95):
        raise RuntimeError(f"Self-test accuracy too low: {passed}/{len(test_cases)}")


def build_embeddings(
    out_npz: Path,
    cache_dir: Path,
    svd_dims: int = 48,
    keep_cache: bool = False,
    harvest: bool = True,
    max_harvest_per_role: int = 120,
    harvest_min_proto: float = 0.53,
    harvest_min_margin: float = 0.08,
    harvest_min_seed_sim: float = 0.40,
) -> None:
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
    role_sim = np.clip(role_sim_f32 / row_max, 0.0, 1.0).astype(np.float16)  # (V_cur, R)
    curated_count = len(vocab)

    # 3b. Optionally harvest unseen multilingual anatomy words from E5's 250k tokenizer vocab.
    harv_mat_384 = np.zeros((0, vocab_mat_384.shape[1]), dtype=np.float32)
    if harvest:
        harv_words, harv_role_sim, harv_mat_384 = _harvest_e5_vocabulary(
            session=session,
            tokenizer=tokenizer,
            tok_json=tok_json,
            curated_vocab=vocab,
            curated_mat_384=vocab_mat_384,
            anchor_role_idx=np.array(anchor_role_idx, dtype=np.int64),
            roles=roles,
            min_proto_sim=harvest_min_proto,
            min_margin=harvest_min_margin,
            min_kth_seed_sim=harvest_min_seed_sim,
            max_per_role=max_harvest_per_role,
        )
        if harv_words:
            vocab = vocab + harv_words
            role_sim = np.concatenate([role_sim, harv_role_sim], axis=0)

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
    all_xc = (
        np.concatenate([xc, harv_mat_384 - mu], axis=0)
        if len(harv_mat_384) > 0
        else xc
    )
    vocab_proj = all_xc @ basis
    vocab_proj /= np.maximum(np.linalg.norm(vocab_proj, axis=-1, keepdims=True), 1e-8)

    meta = {
        "model_id": MODEL_ID,
        "license": MODEL_LICENSE,
        "raw_dim": int(vocab_mat_384.shape[1]),
        "svd_dim": int(k),
        "num_vocab": len(vocab),
        "curated_vocab": curated_count,
        "harvested_vocab": len(vocab) - curated_count,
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
    parser.add_argument("--no-harvest", action="store_true", help="Skip harvesting unseen words from E5 tokenizer")
    parser.add_argument("--max-harvest-per-role", type=int, default=120, help="Max harvested words per anatomical role")
    parser.add_argument("--harvest-min-proto", type=float, default=0.53, help="Min centered sub-concept prototype cosine")
    parser.add_argument("--harvest-min-margin", type=float, default=0.08, help="Min top1-top2 prototype margin")
    parser.add_argument("--harvest-min-seed-sim", type=float, default=0.40, help="Min 5th-best seed consensus cosine")
    args = parser.parse_args()
    build_embeddings(
        args.out,
        args.cache_dir,
        svd_dims=args.svd_dims,
        keep_cache=args.keep_cache,
        harvest=not args.no_harvest,
        max_harvest_per_role=args.max_harvest_per_role,
        harvest_min_proto=args.harvest_min_proto,
        harvest_min_margin=args.harvest_min_margin,
        harvest_min_seed_sim=args.harvest_min_seed_sim,
    )


if __name__ == "__main__":
    main()
