"""pytest configuration — ensure src/ is on sys.path."""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]   # 04_fraud_ato_features/
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT.parent.parent))  # repo root/ for shared
