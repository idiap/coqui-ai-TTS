import re
from collections import deque
from enum import Enum
from typing import NamedTuple

import six

_DEF_PUNCS = ';:,.!?¡¿—…"«»“”'


class PuncPosition(Enum):
    """Enum for the punctuations positions"""

    BEGIN = 0
    END = 1
    MIDDLE = 2


class _PUNC_IDX(NamedTuple):
    punc: str
    position: PuncPosition


class Punctuation:
    """Handle punctuations in text.

    Just strip punctuations from text or strip and restore them later.

    Args:
        puncs (str): The punctuations to be processed. Defaults to `_DEF_PUNCS`.

    Example:
        >>> punc = Punctuation()
        >>> punc.strip("This is. example !")
        'This is example'

        >>> text_striped, punc_map = punc.strip_to_restore("This is. example !")
        >>> ' '.join(text_striped)
        'This is example'

        >>> text_restored = punc.restore(text_striped, punc_map)
        >>> text_restored[0]
        'This is. example !'
    """

    def __init__(self, puncs: str = _DEF_PUNCS) -> None:
        self.puncs = puncs

    @staticmethod
    def default_puncs() -> str:
        """Return default set of punctuations."""
        return _DEF_PUNCS

    @property
    def puncs(self) -> str:
        return self._puncs

    @puncs.setter
    def puncs(self, value: str) -> None:
        if not isinstance(value, six.string_types):
            raise TypeError("[!] Punctuations must be of type str.")
        self._puncs = "".join(list(dict.fromkeys(list(value))))  # remove duplicates without changing the oreder
        self.puncs_regular_exp = re.compile(rf"(\s*[{re.escape(self._puncs)}]+\s*)+")

    def strip(self, text: str) -> str:
        """Remove all the punctuations by replacing with `space`.

        Args:
            text (str): The text to be processed.

        Example::

            "This is. example !" -> "This is example "
        """
        return re.sub(self.puncs_regular_exp, " ", text).rstrip().lstrip()

    def strip_to_restore(self, text: str) -> tuple[list[str], list[_PUNC_IDX]]:
        """Remove punctuations from text to restore them later.

        Args:
            text (str): The text to be processed.

        Examples ::

            "This is. example !" -> [["This is", "example"], [".", "!"]]

        """
        stripped, puncs = self._strip_to_restore(text)
        return stripped, puncs

    def _strip_to_restore(self, text: str) -> tuple[list[str], list[_PUNC_IDX]]:
        """Auxiliary method for Punctuation.preserve()"""
        matches = list(re.finditer(self.puncs_regular_exp, text))
        if not matches:
            return [text], []
        # the text is only punctuations
        if len(matches) == 1 and matches[0].group() == text:
            return [], [_PUNC_IDX(text, PuncPosition.BEGIN)]
        # build a punctuation map to be used later to restore punctuations
        puncs = []
        for match in matches:
            position = PuncPosition.MIDDLE
            if match == matches[0] and text.startswith(match.group()):
                position = PuncPosition.BEGIN
            elif match == matches[-1] and text.endswith(match.group()):
                position = PuncPosition.END
            puncs.append(_PUNC_IDX(match.group(), position))
        # convert str text to a List[str], each item is separated by a punctuation
        splitted_text = []
        for idx, punc in enumerate(puncs):
            split = text.split(punc.punc)
            prefix, suffix = split[0], punc.punc.join(split[1:])
            text = suffix
            if prefix:
                # We don't want to insert an empty string in case of initial punctuation
                splitted_text.append(prefix)
            # if the text does not end with a punctuation, add it to the last item
            if idx == len(puncs) - 1 and suffix:
                splitted_text.append(suffix)
        return splitted_text, puncs

    @classmethod
    def restore(cls, text: list[str], puncs: list[_PUNC_IDX]) -> list[str]:
        """Restore punctuation in a text.

        Args:
            text (str): The text to be processed.
            puncs (List[str]): The list of punctuations map to be used for restoring.

        Examples ::

            ['This is', 'example'], ['.', '!'] -> "This is. example!"

        """
        return cls._restore(text, puncs)

    @classmethod
    def _restore(cls, text: list[str], puncs: list[_PUNC_IDX]) -> list[str]:
        """Auxiliary method for Punctuation.restore()"""
        if not puncs:
            return text

        result: list[str] = []
        remaining = deque(text)
        head_parts: deque[str] = deque([remaining.popleft()]) if remaining else deque()

        for idx, current in enumerate(puncs):
            if not head_parts:
                # nothing have been phonemized, returns the puncs alone
                result.append("".join(m.punc for m in puncs[idx:]))
                return result

            if current.position == PuncPosition.BEGIN:
                head_parts.appendleft(current.punc)
            elif current.position == PuncPosition.END:
                head_parts.append(current.punc)
                result.append("".join(head_parts))
                head_parts = deque([remaining.popleft()]) if remaining else deque()
            elif not remaining:  # pragma: nocover
                # a corner case where the final part of an intermediate
                # mark (I) has not been phonemized
                head_parts.append(current.punc)
            else:
                head_parts.append(current.punc)
                head_parts.append(remaining.popleft())

        if head_parts:
            result.append("".join(head_parts))
        result.extend(remaining)
        return result


# if __name__ == "__main__":
#     punc = Punctuation()
#     text = "This is. This is, example!"

#     print(punc.strip(text))

#     split_text, puncs = punc.strip_to_restore(text)
#     print(split_text, " ---- ", puncs)

#     restored_text = punc.restore(split_text, puncs)
#     print(restored_text)
