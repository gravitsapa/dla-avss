from typing import Callable, TypeVar

T = TypeVar("T")

Transform = Callable[[T], T]
