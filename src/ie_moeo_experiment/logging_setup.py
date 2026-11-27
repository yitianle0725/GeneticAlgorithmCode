from contextlib import contextmanager
import logging


@contextmanager
def file_logger(name, path, verbose=False):
    logger = logging.Logger(name, logging.DEBUG if verbose else logging.INFO)
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s pid=%(process)d %(message)s"))
    logger.addHandler(handler)
    try:
        yield logger
    finally:
        logger.removeHandler(handler)
        handler.close()
