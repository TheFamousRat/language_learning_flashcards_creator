from __future__ import annotations

from collections.abc import Hashable
from functools import cached_property
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas


class WordFrequencies:
    WORD_COLUMN = "word"
    FREQUENCY_COLUMN = "frequency"
    LOG_PROBABILITY_COLUMN = "log_probability"
    CUMULATIVE_DISTRIBUTION_COLUMN = "cumulative"

    def __init__(self, frequencies_df: pandas.DataFrame) -> None:
        self._frequencies_df = frequencies_df

    @classmethod
    def _filter_valid_tokens(cls, words: pandas.Series) -> pandas.Series:
        words = words[words.str.count(r"\.") == 0]
        words = words[words.str.count(r"\d") == 0]
        words = words[words.str.count(r"-") < 2]

        repeated_letter_sequences = words.str.findall(r"((.)\2+)")
        words = words[
            repeated_letter_sequences.apply(
                lambda matches: max([len(match[0]) for match in matches], default=0)
            )
            < 3
        ]

        return words

    @classmethod
    def _from_frequencies_df(cls, frequencies_df: pandas.DataFrame) -> WordFrequencies:
        frequencies_df[cls.WORD_COLUMN] = frequencies_df[cls.WORD_COLUMN].astype(str)
        frequencies_df[cls.FREQUENCY_COLUMN] = frequencies_df[
            cls.FREQUENCY_COLUMN
        ].astype(int)

        frequencies_df = frequencies_df.drop_duplicates(cls.WORD_COLUMN)
        frequencies_df = frequencies_df.dropna()

        valid_words = cls._filter_valid_tokens(words=frequencies_df[cls.WORD_COLUMN])
        frequencies_df = frequencies_df[frequencies_df.index.isin(valid_words.index)]

        total_frequencies = frequencies_df[cls.FREQUENCY_COLUMN].sum()

        frequencies_df[cls.LOG_PROBABILITY_COLUMN] = np.log10(
            frequencies_df[cls.FREQUENCY_COLUMN]
        ) - np.log10(total_frequencies)

        frequencies_df[cls.CUMULATIVE_DISTRIBUTION_COLUMN] = (
            frequencies_df[cls.LOG_PROBABILITY_COLUMN]
            .pipe(lambda x: np.power(10.0, x))
            .cumsum()
        )

        frequencies_df = frequencies_df.dropna()
        frequencies_df = frequencies_df.set_index(cls.WORD_COLUMN)

        return WordFrequencies(frequencies_df=frequencies_df)

    @classmethod
    def from_word_to_frequency_dict(
        cls, word_to_frequency: dict[str, int]
    ) -> WordFrequencies:
        frequencies_df = (
            pandas.DataFrame.from_dict(word_to_frequency, orient="index")
            .reset_index()
            .rename(columns={"index": cls.WORD_COLUMN, 0: cls.FREQUENCY_COLUMN})
        )

        return cls._from_frequencies_df(frequencies_df=frequencies_df)

    @classmethod
    def from_file(
        cls,
        word_frequencies_file: Path,
        sep: str,
        has_header: bool,
        words_column: Hashable,
        frequencies_column: Hashable,
    ) -> WordFrequencies:
        source_frequencies_df = pandas.read_csv(
            filepath_or_buffer=word_frequencies_file,
            sep=sep,
            header="infer" if has_header else None,
        )
        source_frequencies_df = source_frequencies_df.rename(
            columns={
                words_column: cls.WORD_COLUMN,
                frequencies_column: cls.FREQUENCY_COLUMN,
            }
        )

        return cls._from_frequencies_df(frequencies_df=source_frequencies_df)

    def __contains__(self, word: str) -> bool:
        return word in self._frequencies_df.index

    @cached_property
    def word_to_frequency(self) -> dict[str, int]:
        return self._get_word_to_value_dict(column_name=self.FREQUENCY_COLUMN)

    @cached_property
    def word_to_log_probability(self) -> dict[str, float]:
        return self._get_word_to_value_dict(column_name=self.LOG_PROBABILITY_COLUMN)

    @cached_property
    def word_to_cumulative_distribution(self) -> dict[str, float]:
        return self._get_word_to_value_dict(
            column_name=self.CUMULATIVE_DISTRIBUTION_COLUMN
        )

    def _get_word_to_value_dict(self, column_name: str) -> dict[str, Any]:
        return cast(dict[str, Any], self._frequencies_df[column_name].to_dict())

    @cached_property
    def longest_word_length(self) -> int:
        return self._frequencies_df.index.map(len).max()
