from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from components.product_app import research_and_validation
research_and_validation()
