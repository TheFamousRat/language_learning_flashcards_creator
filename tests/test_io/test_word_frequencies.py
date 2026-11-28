import numpy as np

from deck_generation.io.word_frequencies import WordFrequencies


def test_it_properly_formats_a_word_frequency_dictionary() -> None:
    word_to_freq: dict[str, int] = {
        "alors": 400,
        "aujourd'hui": 160,
        "je": 25000,
        "ne": 6500,
        "pas": 17000,
        "sais": 3500,
        "si": 4500,
        "que": 12000,
        "vu": 1200,
        "hier": 450,
        "encore": 1800,
        "ici": 2500,
        "mange": 80,
        "mangé": 150,
        "homme": 900,
        "a": 15000,
    }
    total_frequencies = 91140

    word_frequencies = WordFrequencies.from_word_to_frequency_dict(
        word_to_frequency=word_to_freq
    )

    for word, freq in word_to_freq.items():
        assert word in word_frequencies
        assert freq == word_frequencies.word_to_frequency[word]
        assert np.isclose(
            np.log10(freq / total_frequencies),
            word_frequencies.word_to_log_probability[word],
        )

    assert np.isclose(
        1,
        sum(
            [
                10**log_prob
                for log_prob in word_frequencies.word_to_log_probability.values()
            ]
        ),
    )
