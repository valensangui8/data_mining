import glob
import os
from typing import List


def find_csv_files(data_dir: str) -> List[str]:
    """
    Recursively find CSV files under data_dir.
    Returns sorted list of absolute paths.
    """
    pattern = os.path.join(os.path.abspath(data_dir), "**", "*.csv")
    files = glob.glob(pattern, recursive=True)
    files = [os.path.abspath(p) for p in files]
    files.sort()
    return files

