"""LeRobot v3 dataset writer and validation.

Writer imports stay lazy so importing this package under the ROS Humble
Python 3.10 interpreter does not pull in LeRobot.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .writer import DatasetWriterClient, DatasetWriterService

__all__ = ["DatasetWriterClient", "DatasetWriterService"]


def __getattr__(name: str):
    if name in __all__:
        from .writer import DatasetWriterClient, DatasetWriterService

        return {
            "DatasetWriterClient": DatasetWriterClient,
            "DatasetWriterService": DatasetWriterService,
        }[name]
    raise AttributeError(name)
