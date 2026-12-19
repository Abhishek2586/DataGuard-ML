import logging

def get_logger() -> logging.Logger:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return logging.getLogger("dataguard")


def stage_log(stage: str, message: str, *args) -> None:
    """Readable stage messages using the existing centralized logger."""
    get_logger().info("[%s] " + message, stage.upper(), *args)
