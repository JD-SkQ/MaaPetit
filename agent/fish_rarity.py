"""Fish species quality catalog and rarity resolution for 《星布谷地》(Petit Planet).

Registration-free module shared by `fishing_stats.py`, `fishing_vision.py`, and
offline tests. Every current fish species in Petit Planet has a fixed rarity tier:
- `gold` (金色品质 / 顶级)
- `purple` (紫色品质 / 特优)
- `normal` (普通品质)

For future species not yet present in the static catalog, runtime toast-badge
rarity (`"gold"` or `"purple"` from `inspect_catch_toast_rarity`) is honored as
fallback so new patches work seamlessly.
"""
from __future__ import annotations

import re
import unicodedata

RARE_TIERS = ("gold", "purple")

GOLD_FISH_NAMES: frozenset[str] = frozenset(
    {
        "红月雷龙",
        "哲罗鲑",
        "金鳟",
        "红鲑",
        "小盾鳢",
        "暗雷龙",
        "草绳恐龙鱼",
        "蓝翼蓝珍珠",
        "暴君银板",
        "费氏舌鳎",
        "彩虹雷龙",
        "亚东鲑",
        "电光毒药灯",
        "鳇鱼",
        "巨骨舌鱼",
        "鳄雀鳝",
        "银龙鱼",
        "多鳞沙粒魟",
        "白斑狗鱼",
        "黑斑狗鱼",
        "大头蚓鳗",
        "青衣鱼",
        "花尾燕魟",
        "月亮鱼",
        "美丽月蝶鱼",
        "红薄荷神仙鱼",
        "豹纹魟",
        "黄金蝶鱼",
        "黄鳍金枪鱼",
        "虹彩鹦嘴鱼",
        "鞭尾魟",
        "蓝鳍金枪鱼",
        "香拟花鮨",
        "皇帝星斑",
        "彩虹仙女龙鱼",
        "海草龙鱼",
        "翻车鲀",
        "黑斑条尾魟",
        "孔雀鲆",
        "黑鲔",
        "黄金突额隆头鱼",
    }
)

PURPLE_FISH_NAMES: frozenset[str] = frozenset(
    {
        "三色锦鲤",
        "虹鳟",
        "斑腰单孔鲀",
        "金球鲀",
        "一眉道人鱼",
        "红纹刺鳅",
        "玫瑰鿕",
        "太阳鱼",
        "青鳉",
        "阴影钝鲈",
        "白云金丝鱼",
        "黄金鳉",
        "青竹鱼",
        "红绿灯鱼",
        "地图鱼",
        "黑珍珠鱂",
        "帝王三间鱼",
        "红钻吸鳅",
        "鹿斑浅黄锦鲤",
        "彩石鳑鲏",
        "红纹鳜",
        "花鳅",
        "七彩水晶旗",
        "大马哈鱼",
        "池沼公鱼",
        "樱鳟",
        "翡翠斑马鱼",
        "彩虹鱥",
        "闪光银板",
        "糖果斑点鳅",
        "薄荷炫彩灯鱼",
        "伯氏妊丽鱼",
        "雪丽旗鳉",
        "带纹狗鱼",
        "写鲤",
        "黑鱼",
        "蓝唐王鱼",
        "宅泥鱼",
        "黑带软棘鱼",
        "松毬鱼",
        "主刺盖鱼",
        "大黄鱼",
        "花鮨",
        "烛光鱼",
        "黄身海猪鱼",
        "青点鹦嘴鱼",
        "横带唇鱼",
        "甲尻鱼",
        "蓝刺尾鱼",
        "革鲹",
        "红点石斑鱼",
        "四线拉隆鱼",
        "箱鲀",
        "小丑鱼",
        "双带狐狸鱼",
        "角鳎",
        "鳕鱼",
        "虎河鲀",
        "小鳞犬牙鱼",
        "赤魟",
        "云纹蛇鳝",
        "东星斑",
        "帝王鲑",
        "真多棘鳞鲀",
        "半光密光鳃鱼",
        "狮鲆",
        "豹鳎",
        "蓝斑条尾魟",
    }
)

NORMAL_FISH_NAMES: frozenset[str] = frozenset(
    {
        "草鱼",
        "食蚊鱼",
        "青鱼",
        "罗非鱼",
        "彩虹鲷",
        "香鱼",
        "水虎鱼",
        "蛇仔鱼",
        "马口鱼",
        "蓝刀鱼",
        "淡黑镊丽鱼",
        "银鱼",
        "暗纹东方鲀",
        "鲫鱼",
        "淡红墨头鱼",
        "红衫鱼",
        "金翅雀鲷",
        "银鲳",
        "沙丁鱼",
        "蓝带荷包鱼",
        "鲑鱼",
        "小黄鱼",
        "鳀鱼",
        "遮目鱼",
        "潜水艇河鲀",
        "多宝鱼",
        "裸胸鳝",
        "弓纹刺盖鱼",
        "大牙斑鲆",
        "黄脚立",
        "角扳机鲀",
        "老虎斑",
        "云果的草鱼",
    }
)

# Additional official species present in 《星布谷地》 catch dialogues (including upcoming/seasonal entries).
EXTRA_FISH_NAMES: frozenset[str] = frozenset(
    {
        "乌鲳",
        "军鱼",
        "副金翅雀鲷",
        "叉斑锉鳞鲀",
        "大盖巨脂鲤",
        "巴卡雷龙",
        "带纹矛耙丽鱼",
        "斑纹南犁头鳐",
        "月锉鳞鲀",
        "条纹花高鳉",
        "柴鱼",
        "波纹裸胸鳝",
        "满天星黑白魟",
        "火兔灯鱼",
        "珠樱鮨",
        "电鳗",
        "白胸刺尾鱼",
        "短线蚓鳗",
        "红尾扳机鲀",
        "红尾鲇",
        "纹带拟花鮨",
        "细点石斑鱼",
        "美丽小条鳅",
        "美丽新异鳉",
        "翘嘴鱼",
        "胭脂水虎鱼",
        "蓝灯鱼",
        "血斑雷龙",
        "血红宝石鲷",
        "过山鲫",
        "迷你灯鱼",
        "透红小丑鱼",
        "金鲳",
        "金黄突额隆头鱼",
        "金龙鱼",
        "钻石彩虹鲫",
        "阿氏锉鳞鲀",
        "鲯鳅",
        "鸳鸯鮨",
        "黄尾鰤",
        "黄金鲀",
        "龙趸",
    }
)

ALL_KNOWN_FISH_NAMES: frozenset[str] = (
    GOLD_FISH_NAMES | PURPLE_FISH_NAMES | NORMAL_FISH_NAMES | EXTRA_FISH_NAMES
)

# English in-game labels mapped to the existing ledger keys. Sources checked in Dec 2026.
# https://gamenavi.net/zh/petit-planet/tools/creature-finder/
# https://gamewith.ai/petitplanet/en/creatures/fish
# https://wiki.biligame.com/xbgd/%E9%B1%BC%E7%B1%BB
ENGLISH_FISH_ALIASES: dict[str, str] = {
    "alligator gar": "鳄雀鳝",
    "anchovy": "鳀鱼",
    "arapaima": "巨骨舌鱼",
    "argus snakehead": "黑鱼",
    "barred spinefoot": "双带狐狸鱼",
    "bay salmon": "鲑鱼",
    "black carp": "青鱼",
    "black saddled coral grouper": "皇帝星斑",
    "black tilapia": "罗非鱼",
    "blackfin pearlfish": "黑珍珠鱂",
    "blackspot tuskfish": "青衣鱼",
    "blackspotted pike": "黑斑狗鱼",
    "blue blanquillo": "黑带软棘鱼",
    "blue neon cichlid": "蓝翼蓝珍珠",
    "blue tang": "蓝刺尾鱼",
    "blue trim parrotfish": "青点鹦嘴鱼",
    "bluecheek butterflyfish": "黄金蝶鱼",
    "bluefin tuna": "黑鲔",
    "bluegill": "太阳鱼",
    "bluelined angelfish": "蓝带荷包鱼",
    "bluespotted ribbontail ray": "蓝斑条尾魟",
    "brown marbled grouper": "老虎斑",
    "burtons mouthbrooder": "伯氏妊丽鱼",
    "calico koi": "三色锦鲤",
    "canary wrasse": "黄身海猪鱼",
    "cherry salmon": "樱鳟",
    "chum salmon": "大马哈鱼",
    "clownfish": "小丑鱼",
    "cod": "鳕鱼",
    "dwarf snakehead": "彩虹雷龙",
    "eel loach": "蛇仔鱼",
    "electric yellow cichlid": "淡黑镊丽鱼",
    "emperor angelfish": "主刺盖鱼",
    "fairy basslet": "香拟花鮨",
    "fire eel": "红纹刺鳅",
    "four line wrasse": "四线拉隆鱼",
    "giant bluefin tuna": "蓝鳍金枪鱼",
    "giant freshwater stingray": "多鳞沙粒魟",
    "giant snakehead": "小盾鳢",
    "gold leopard dojo loach": "糖果斑点鳅",
    "golden pinecone fish": "松毬鱼",
    "golden puffer": "金球鲀",
    "golden rainbow trout": "金鳟",
    "golden threadfin bream": "红衫鱼",
    "golden wonder killifish": "黄金鳉",
    "goldfish": "鲫鱼",
    "grass carp": "草鱼",
    "gray angelfish": "弓纹刺盖鱼",
    "half and half chromis": "半光密光鳃鱼",
    "hooksnout carp": "马口鱼",
    "hummingbird tetra": "七彩水晶旗",
    "kaluga": "鳇鱼",
    "king salmon": "帝王鲑",
    "large yellow croaker": "大黄鱼",
    "largetooth flounder": "大牙斑鲆",
    "leatherjacket fish": "革鲹",
    "leopard coral grouper": "东星斑",
    "leopard flounder": "狮鲆",
    "leopard whipray": "豹纹魟",
    "lights bitterling": "彩石鳑鲏",
    "longtail butterfly ray": "花尾燕魟",
    "lyretail killifish": "雪丽旗鳉",
    "milkfish": "遮目鱼",
    "mint tetra": "薄荷炫彩灯鱼",
    "moonfish": "月亮鱼",
    "mosquitofish": "食蚊鱼",
    "neon tetra": "红绿灯鱼",
    "noodlefish": "银鱼",
    "obscure pufferfish": "暗纹东方鲀",
    "obscure snakehead": "暗雷龙",
    "ocean sunfish": "翻车鲀",
    "orange blotched pacu": "暴君银板",
    "orangeback fairy wrasse": "彩虹仙女龙鱼",
    "orangeside triggerfish": "真多棘鳞鲀",
    "ornate angelfish": "美丽月蝶鱼",
    "oscar": "地图鱼",
    "peacock flounder": "孔雀鲆",
    "peacock sole": "豹鳎",
    "peppermint angelfish": "红薄荷神仙鱼",
    "phoenix barb": "青竹鱼",
    "pink square anthias": "花鮨",
    "pinktail triggerfish": "角扳机鲀",
    "piranha": "水虎鱼",
    "pond smelt": "池沼公鱼",
    "rainbow parrotfish": "虹彩鹦嘴鱼",
    "rainbow shiner": "彩虹鱥",
    "rainbow trout": "虹鳟",
    "red breasted wrasse": "横带唇鱼",
    "red garra": "淡红墨头鱼",
    "red hind": "红点石斑鱼",
    "red line torpedo barb": "一眉道人鱼",
    "red spotted loach": "红钻吸鳅",
    "red stingray": "赤魟",
    "red striped perch": "红纹鳜",
    "red tilapia": "彩虹鲷",
    "redfin pickerel": "带纹狗鱼",
    "redmoon snakehead": "红月雷龙",
    "regal tang": "蓝唐王鱼",
    "rice fish": "青鳉",
    "river tonguesole": "费氏舌鳎",
    "river trout": "亚东鲑",
    "ropefish": "草绳恐龙鱼",
    "rose danio": "玫瑰鿕",
    "round ribbontail ray": "黑斑条尾魟",
    "royal angelfish": "甲尻鱼",
    "royal tetra": "电光毒药灯",
    "sardine": "沙丁鱼",
    "seagrass wrasse": "海草龙鱼",
    "shadow bass": "阴影钝鲈",
    "sharpbelly": "蓝刀鱼",
    "sheepshead wrasse": "黄金突额隆头鱼",
    "shiro utsuri koi": "写鲤",
    "silver arowana": "银龙鱼",
    "silver pacu": "闪光银板",
    "silver pomfret": "银鲳",
    "small yellow croaker": "小黄鱼",
    "smallscale toothfish": "小鳞犬牙鱼",
    "snowflake moray": "云纹蛇鳝",
    "sockeye salmon": "红鲑",
    "spaghetti eel": "大头蚓鳗",
    "speckled peacock bass": "帝王三间鱼",
    "spined loach": "花鳅",
    "spiny hatchetfish": "烛光鱼",
    "sweetfish": "香鱼",
    "taimen": "哲罗鲑",
    "target puffer": "斑腰单孔鲀",
    "tiger puffer": "虎河鲀",
    "turbot": "多宝鱼",
    "unicorn sole": "角鳎",
    "whiptail stingray": "鞭尾魟",
    "white cloud minnow": "白云金丝鱼",
    "whitespotted pike": "白斑狗鱼",
    "whitetail dascyllus": "宅泥鱼",
    "yellow boxfish": "箱鲀",
    "yellow dappled koi": "鹿斑浅黄锦鲤",
    "yellowback demoiselle": "金翅雀鲷",
    "yellowfin seabream": "黄脚立",
    "yellowfin tuna": "黄鳍金枪鱼",
    "zebrafish": "翡翠斑马鱼",
}


_ENGLISH_WORD_RE = re.compile(r"[^\W_]+")
_APOSTROPHE_TRANSLATION = str.maketrans("", "", "'’‘")


def normalize_english_ocr_text(text: str) -> str:
    """Fold case, whitespace and separators while keeping English word boundaries."""
    folded = unicodedata.normalize("NFKC", text).casefold().translate(_APOSTROPHE_TRANSLATION)
    return " ".join(_ENGLISH_WORD_RE.findall(folded))


_TRAD_TO_SIMP = str.maketrans(
    {
        "魚": "鱼",
        "鮭": "鲑",
        "鯧": "鲳",
        "鱒": "鳟",
        "鯉": "鲤",
        "鱸": "鲈",
        "鰻": "鳗",
        "鰍": "鳅",
        "鮪": "鲔",
        "鯛": "鲷",
        "鱖": "鳜",
        "鱈": "鳕",
        "鯽": "鲫",
        "鱔": "鳝",
        "鰉": "鳇",
        "鰭": "鳍",
        "紅": "红",
        "藍": "蓝",
        "黃": "黄",
        "銀": "银",
        "東": "东",
        "雲": "云",
        "紋": "纹",
        "龍": "龙",
        "鱷": "鳄",
        "帶": "带",
        "麗": "丽",
        "點": "点",
        "線": "线",
        "鱗": "鳞",
        "雙": "双",
        "條": "条",
        "頭": "头",
        "體": "体",
        "烏": "乌",
        "鰣": "鲥",
    }
)

# Deterministic OCR / variant aliases observed in real catch logs.
_OCR_FISH_ALIASES: dict[str, str] = {
    "赤红": "赤魟",
    "花尾燕红": "花尾燕魟",
    "豹纹红": "豹纹魟",
    "鞭尾红": "鞭尾魟",
    "黑斑条尾红": "黑斑条尾魟",
    "蓝斑条尾红": "蓝斑条尾魟",
    "多鳞沙粒红": "多鳞沙粒魟",
    "虎河豚": "虎河鲀",
    "翻车豚": "翻车鲀",
    "金球豚": "金球鲀",
    "箱豚": "箱鲀",
    "斑腰单孔豚": "斑腰单孔鲀",
    "真多棘鳞豚": "真多棘鳞鲀",
    "暗纹东方豚": "暗纹东方鲀",
    "角扳机豚": "角扳机鲀",
    "潜水艇河豚": "潜水艇河鲀",
    "松球鱼": "松毬鱼",
    "黑珍珠鳉": "黑珍珠鱂",
    "红杉鱼": "红衫鱼",
    "玫瑰䰾": "玫瑰鿕",
    "玫瑰鲃": "玫瑰鿕",
}


def normalize_fish_lookup_name(name: str | None) -> str:
    """Normalize a fish name for rarity lookup without altering stored display names."""
    cleaned = str(name or "").strip()
    if not cleaned:
        return ""
    if cleaned in ALL_KNOWN_FISH_NAMES:
        return cleaned
    english_name = ENGLISH_FISH_ALIASES.get(normalize_english_ocr_text(cleaned))
    if english_name:
        return english_name
    simplified = cleaned.translate(_TRAD_TO_SIMP)
    return _OCR_FISH_ALIASES.get(simplified, simplified)


def lookup_species_rarity(name: str | None) -> str | None:
    """Return `"gold" | "purple" | "normal"` for a known fish species, or `None` if unknown."""
    key = normalize_fish_lookup_name(name)
    if not key:
        return None
    if key in GOLD_FISH_NAMES:
        return "gold"
    if key in PURPLE_FISH_NAMES:
        return "purple"
    if key in NORMAL_FISH_NAMES:
        return "normal"
    return None


def resolve_fish_rarity(name: str | None, observed_rarity: str | None = None) -> str | None:
    """Resolve `"gold" | "purple"` rarity for a catch or species.

    Known species use their exact intrinsic game rarity so glare/toast-color noise never
    mislabels ordinary fish as purple/gold. Unknown or unidentified catches fall back to
    the runtime toast-badge rarity when it is `"gold"` or `"purple"`.
    """
    species_rarity = lookup_species_rarity(name)
    if species_rarity in RARE_TIERS:
        return species_rarity
    if species_rarity == "normal":
        return None
    obs = str(observed_rarity or "").strip().lower()
    if obs in RARE_TIERS:
        return obs
    return None
