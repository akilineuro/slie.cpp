"""Synthetic arrivals. All deadlines start when the entire cohort is due."""


def burst_size(config, count):
    width = config.get("burst", 1)
    if type(width) is not int or width < 1 or count % width:
        raise ValueError("expected a positive burst size dividing the request count")
    return width


def scheduled(index, config):
    width = config.get("burst", 1)
    return (index - index % width) / config["rate"]
