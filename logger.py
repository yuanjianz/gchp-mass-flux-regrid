import logging
import sys


def setup_logger(rank, role, level=logging.INFO):
    """
    Configures a logger with Rank information and timestamps.

    Args:
        rank (int): The MPI rank of the current process.
        name (str): Name of the logger.
        level (int): Logging level (e.g., logging.INFO).

    Returns:
        logging.Logger: Configured logger instance.
    """
    logger = logging.getLogger(role)
    logger.setLevel(level)

    # Prevent adding duplicate handlers if setup is called multiple times
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        # Format: [Time] [Rank ID] [Level] [Role]: Message
        formatter = logging.Formatter(
            f'[%(asctime)s] [Rank {rank:03d}] [%(levelname)s] [{role}]: %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S',
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


def log_exception(logger, exc):
    """
    Specifically used to log exception stack traces.
    """
    logger.error("Uncaught exception occurred", exc_info=exc)
