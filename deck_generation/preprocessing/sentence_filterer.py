from __future__ import annotations

import logging
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas
import tqdm

from deck_generation.constants import (
    RAREST_WORD_COL_NAME,
    RAREST_WORD_FREQ_COL_NAME,
    SENTENCES_WORDS_COL_NAME,
)
from deck_generation.deck_generation.config import SentenceFilteringConfig
from deck_generation.preprocessing.sentences_dataset import SentencesDataset
from deck_generation.preprocessing.viterbi_tokenizer import ViterbiTokenizer

_logger = logging.getLogger(name=__name__)
_logger.setLevel(level=logging.DEBUG)


class SentenceFilterer:
    def __init__(
        self,
        sentences_dataset: SentencesDataset,
        word_to_freq: dict[str, int],
        config: SentenceFilteringConfig,
    ) -> None:
        self.sentences_dataset = sentences_dataset
        self.word_to_freq = word_to_freq
        self.config = config

    @classmethod
    def from_dataset(
        cls,
        sentences_dataset: SentencesDataset,
        word_frequency_file_path: Path,
        config: SentenceFilteringConfig,
    ) -> SentenceFilterer:
        word_freq_df = pandas.read_csv(
            filepath_or_buffer=word_frequency_file_path, sep=" ", names=["Word", "freq"]
        )
        word_freq_df["Word"] = word_freq_df["Word"].astype(str)
        word_freq_df["freq"] = word_freq_df["freq"].astype(int)
        word_freq_df = word_freq_df.dropna()

        word_to_freq: dict[str, int] = dict(
            zip(word_freq_df["Word"], word_freq_df["freq"])
        )

        return SentenceFilterer(
            sentences_dataset=sentences_dataset,
            word_to_freq=word_to_freq,
            config=config,
        )

    def _get_filtered_similar_sentences_indices(
        self, sentences_group_words: pandas.Series, group_word: str
    ) -> pandas.Index:
        group_size = len(sentences_group_words)
        kept_indices_mask = np.ones(shape=(group_size), dtype=bool)

        sentences_unique_words = sentences_group_words.apply(
            lambda sentence: set(sentence).difference({group_word})
        )
        group_unique_words: set[str] = set()
        for words in sentences_group_words:
            group_unique_words.update(words)
        word_to_idx = {word: i for i, word in enumerate(group_unique_words)}
        weights_matrix = np.zeros(
            shape=(group_size, len(group_unique_words)), dtype=np.float32
        )
        for sentence_idx, sentence_words in enumerate(sentences_unique_words):
            for word in sentence_words:
                word_idx = word_to_idx[word]
                word_weight = 1.0 / np.sqrt(self.word_to_freq[word])
                weights_matrix[sentence_idx, word_idx] = word_weight

        intersection_mat = weights_matrix @ weights_matrix.T
        cardinality_mat = np.repeat(
            (weights_matrix**2.0).sum(axis=1)[None, :], group_size, axis=0
        )
        union_mat = cardinality_mat + cardinality_mat.T - intersection_mat
        sim_matrix = intersection_mat / union_mat
        np.fill_diagonal(sim_matrix, 0)

        while sim_matrix.max() > self.config.max_sentence_similarity_per_new_word:
            index_to_remove = np.unravel_index(sim_matrix.argmax(), sim_matrix.shape)[0]
            sim_matrix[index_to_remove, :] = 0
            sim_matrix[:, index_to_remove] = 0
            kept_indices_mask[index_to_remove] = False

            if kept_indices_mask.sum() == self.config.max_sentences_count_per_new_word:
                break

        remaining_indices = sentences_group_words.index[kept_indices_mask]
        if len(remaining_indices) > self.config.max_sentences_count_per_new_word:
            remaining_sentences_by_length = (
                sentences_group_words[remaining_indices]
                .apply(len)
                .sort_values(ascending=False)
            )
            remaining_indices = remaining_sentences_by_length.index[
                : self.config.max_sentences_count_per_new_word
            ]

        return remaining_indices

    def _get_filtered_group_sentences_indices(
        self, sentences_df: pandas.DataFrame
    ) -> pandas.Index:
        sentences_groups_by_rarest_word = sentences_df.groupby(RAREST_WORD_COL_NAME)
        filtered_sentences_indexes = pandas.Index([])
        for group_word, sentences_group in tqdm.tqdm(
            sentences_groups_by_rarest_word,
            desc="   Removing similar sentences in groups...",
        ):
            group_size = len(sentences_group)
            kept_indices = sentences_group.index

            if group_size > self.config.max_sentences_count_per_new_word:
                kept_indices = self._get_filtered_similar_sentences_indices(
                    sentences_group_words=sentences_group[SENTENCES_WORDS_COL_NAME],
                    group_word=group_word,
                )

            filtered_sentences_indexes = filtered_sentences_indexes.append(kept_indices)

        return filtered_sentences_indexes

    def _get_rarest_word(self, sentences_words: pandas.Series) -> pandas.DataFrame:
        def _get_nth_rarest_word(words_list: list[str]) -> tuple[str, int]:
            word_to_freq = {word: self.word_to_freq[word] for word in words_list}
            word_frequency_sorted = sorted(
                word_to_freq.items(), key=lambda item: item[1]
            )
            return word_frequency_sorted[
                min(self.config.rarest_word_rank - 1, len(word_frequency_sorted) - 1)
            ]

        rarest_word_and_frequency_tuples = sentences_words.apply(_get_nth_rarest_word)

        return pandas.DataFrame(
            rarest_word_and_frequency_tuples.to_list(),
            index=rarest_word_and_frequency_tuples.index,
        )

    def get_filtered_sentences_df(
        self,
    ) -> pandas.DataFrame:
        _logger.info("Running sentence filtering.")
        _logger.info("   Removing duplicate entries...")
        sentences_df = self.sentences_dataset.sentences_df

        duplicates_rows_mask = sentences_df[
            SentencesDataset.ORIGINAL_SENTENCES_COLUMN
        ].duplicated()
        if self.sentences_dataset.translated_sentences is not None:
            duplicate_translated_sentences = (
                self.sentences_dataset.translated_sentences.duplicated()
                & self.sentences_dataset.translated_sentences.notna()
            )
            duplicates_rows_mask = duplicates_rows_mask | duplicate_translated_sentences
        sentences_df = sentences_df[~duplicates_rows_mask]

        _logger.info("   Tokenizing entries...")
        tokenizer = ViterbiTokenizer.from_token_frequencies(
            token_frequencies=self.word_to_freq
        )
        with Pool(processes=8) as pool:
            split_words_list = list(
                tqdm.tqdm(
                    pool.imap(
                        func=tokenizer.tokenize_sentence,
                        iterable=sentences_df[
                            SentencesDataset.ORIGINAL_SENTENCES_COLUMN
                        ],
                        chunksize=5_000,
                    ),
                    total=len(sentences_df),
                )
            )

        sentences_df[SENTENCES_WORDS_COL_NAME] = split_words_list

        _logger.info("   Removing entries out of word count range...")
        sentences_lengths = sentences_df[SENTENCES_WORDS_COL_NAME].apply(len)
        sentences_length_mask = (sentences_lengths >= self.config.min_word_count) & (
            sentences_lengths <= self.config.max_word_count
        )
        sentences_df = sentences_df[sentences_length_mask]

        _logger.info("   Ranking sentences by difficulty...")
        sentences_df[[RAREST_WORD_COL_NAME, RAREST_WORD_FREQ_COL_NAME]] = (
            self._get_rarest_word(
                sentences_words=sentences_df[SENTENCES_WORDS_COL_NAME]
            )
        )

        _logger.info("   Removing similar sentences...")
        filtered_sentences_indexes = self._get_filtered_group_sentences_indices(
            sentences_df=sentences_df
        )
        sentences_df = sentences_df.loc[filtered_sentences_indexes].sort_values(
            [RAREST_WORD_FREQ_COL_NAME, RAREST_WORD_COL_NAME], ascending=False
        )

        _logger.info(
            f"Done, {len(sentences_df)} out of {len(self.sentences_dataset.sentences_df)} entries kept."
        )
        return sentences_df
