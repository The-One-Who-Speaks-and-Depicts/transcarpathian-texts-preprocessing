"""
Performs topic modelling for a provided CoNLL-U file.

set_random_seeds (None | int | float | str | bytes | bytearray): fixes all the random seeds
which may be required for topic modelling. By default, uses an integer 1590.
select_form_for_topic_modelling (stanza.models.common.doc.Word) -> str: takes a CoNLL-U word
and selects an available form for topic modelling, prioritising a lemma or a normalised word form
over a raw word form.
perform_topic_modelling (str, PathLike, None | int | float | str | bytes | bytearray):
takes an input file and a path to a directory that is going to contain experiment results.
Optionally also takes a fixed random seed (default value is an integer 1590).
Conducts topic modelling and writes it into a separate file,
the name of which reflects the original, in the provided directory.
"""

from logging import getLogger
from random import seed
from os import environ, PathLike
import re

from ntpath import basename
from numpy.random import RandomState
from pandas import DataFrame

from stanza.utils.conll import CoNLL
from stanza.models.common.doc import Word
from corpus_distance.data_preprocessing.topic_modelling import build_topic_words_for_lect



logger = getLogger('preprocessor')

def set_random_seeds(random_seed: None | int | float | str | bytes | bytearray = 1590) -> None:
    """
    Fixes all the possible random seeds (gensim requires three).

    Params:
        random_seed (None | int | float | str | bytes | bytearray): a fixed random seed
        for reproducibility purposes
    """
    if random_seed is not None and not isinstance(
        random_seed, (int, float, str, bytes, bytearray)
        ):
        raise TypeError(f"Incorrect fixed seed {random_seed}, " \
        "refer to random.seed documentation for details")
    SEED = random_seed
    RandomState(SEED)
    seed(SEED)
    # PYTHONHASHSEED should be equal to zero for it not to interfere with gensim inner workings
    environ["PYTHONHASHSEED"] = "0"
    logger.debug(
        "Random seeds successfully set to %s; PYTHONHASHSEED is fixed to 0.", random_seed
        )


def select_form_for_topic_modelling(word: Word) -> str:
    """
    Returns a form of a word that is the most optimal for topic modelling
    (lemma -> normalised -> regular).

    Params:
        word (Word): a CoNLL-U word
    
    Returns:
        str: a lemma, if a lemma is present; a normalised word for datasets which required
        normalisation, if there is no lemma; otherwise, a word form as provided in a text
    """
    if not isinstance(word, Word):
        raise TypeError(f"word is not a stanza Word object, received {word}")
    logger.debug("Input: %s", word)
    if word.lemma is not None:
        logger.debug("Word %s: lemma %s detected, returning it: %s", word, word.lemma)
        return word.lemma
    misc_keys = word.misc.split('|')
    for key in misc_keys:
        if 'wf' in key:
            new_form = re.sub('\"', '', key)
            new_form = re.sub('wf=', '', new_form)
            logger.debug("Word %s: normalised word form %s detected, returning it", word, new_form)
            return new_form
    logger.warning("Word %s: neither a lemma, nor a normalised word form detected," \
    "using a non-normalised word form", word.text)
    return word.text               


def perform_topic_modelling(
        input_file_path: str, exp_dir: PathLike,
        random_seed: None | int | float | str | bytes | bytearray = 1590
        ) -> None:
    """
    Performs topic modelling and writes its
    results to a given file, storing it in a given directory.

    Params: 
        input_file_path (str): a path to a file to annotate
        exp_dir (str): a folder that should contain experiment results
        random_seed (None | int | float | str | bytes | bytearray): a fixed random seed
        for reproducibility purposes
    """
    logger.debug("Input: %s", locals())
    set_random_seeds(random_seed)
    doc = CoNLL.conll2doc(input_file_path)
    full_text = []
    for sent in doc.sentences:
        for token in sent.tokens:
            for word in token.words:
                full_text.append(select_form_for_topic_modelling(word))
    full_text = ' '.join(full_text)
    df = DataFrame.from_dict({'0': [full_text, '_']}, orient='index', columns=['text', 'lect'])
    topics = build_topic_words_for_lect(df, '_', 2, 7)
    logger.debug("Collected topics are: %s", ", ".join(topics))
    for sent in doc.sentences:
        for token in sent.tokens:
            for word in token.words:
                form_to_check = select_form_for_topic_modelling(word)
                if form_to_check in topics:
                    if word.misc is None:
                        word.misc = 'Topic=True'
                    else:
                        word.misc = word.misc + '|Topic=True'
    name = basename(input_file_path)
    file_to_store = exp_dir / f"topics_{name}"
    CoNLL.write_doc2conll(doc, file_to_store)
    logger.debug("Topic modelling for %s is provided in %s.", input_file_path, file_to_store)

