"""ANIMA WEIMARANER — Wave 10 WARDOG Module.

Paper: CAWM-Mamba: IR-Visible Fusion and Compound Adverse Weather
ArXiv: 2603.02560
"""

from .version import __version__
from .config import WeimaranerConfig, load_config

__all__ = ["__version__", "WeimaranerConfig", "load_config"]
