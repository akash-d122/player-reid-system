import logging
from typing import Optional
import colorlog

def setup_logging(log_level: int = logging.DEBUG, log_file: Optional[str] = None) -> None:
    """
    Set up colored logging for the project.
    By default, logs everything at DEBUG level and above to the console.
    To change the log level, pass a different log_level argument (e.g., logging.INFO).
    """
    handler = colorlog.StreamHandler()
    handler.setFormatter(colorlog.ColoredFormatter(
        '%(log_color)s[%(levelname)s]%(reset)s %(asctime)s - %(name)s: %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        log_colors={
            'DEBUG':    'cyan',
            'INFO':     'green',
            'WARNING':  'yellow',
            'ERROR':    'red',
            'CRITICAL': 'bold_red',
        }
    ))
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)
    root_logger.handlers = [handler]
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(logging.Formatter(
            '[%(levelname)s] %(asctime)s - %(name)s: %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        ))
        file_handler.setLevel(log_level)
        root_logger.addHandler(file_handler)
# To change log level, call setup_logging(log_level=logging.INFO) or similar. 