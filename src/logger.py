import logging 

from src.config import LOG_LEVEL

def get_logger(name:str):
    
    logger = logging.getLogger(name)

    logger.setLevel(LOG_LEVEL.upper())

    if not logger.handlers:

        handler = logging.StreamHandler()

        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(message)s"
        )

        handler.setFormatter(formatter)

        logger.addHandler(handler)

    logger.propagate = False

    return logger
