"""项目全局配置：路径、超参、符号集。"""

from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# 关键目录
SRC_DIR = PROJECT_ROOT / "src"
CONFIGS_DIR = PROJECT_ROOT / "configs"
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DOCS_DIR = PROJECT_ROOT / "docs"
TESTS_DIR = PROJECT_ROOT / "tests"

# 数据子目录
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ANNOTATIONS_DIR = DATA_DIR / "annotations"
SAMPLES_DIR = DATA_DIR / "samples"

# 产物子目录
CHECKPOINTS_DIR = OUTPUTS_DIR / "checkpoints"
LOGS_DIR = OUTPUTS_DIR / "logs"
EXPORTS_DIR = OUTPUTS_DIR / "exports"

# 数学符号类别（Phase 2 扩展）
# 0-9: 数字 10-35: 字母 a-z 36-49: 运算符 + - * / = ( ) [ ] { } . , < > !
SYMBOL_CLASSES = (
    "0 1 2 3 4 5 6 7 8 9 "
    "a b c d e f g h i j k l m n o p q r s t u v w x y z "
    "A B C D E F G H I J K L M N O P Q R S T U V W X Y Z "
    "+ - * / = ( ) [ ] { } . , < > ! ^ _ | : ;".split()
)
NUM_CLASSES = len(SYMBOL_CLASSES)


def get_path(*parts: str) -> Path:
    """拼接相对项目根目录的路径。"""
    return PROJECT_ROOT.joinpath(*parts)
