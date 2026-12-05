"""
Contains validation functions for corpus-level processing.

* check_input_list (list[dict]): checks, whether the provided list
of parameters satisfies the structure
* check_glosses_list (list[str]): checks, whether the parameter is
ineed a list of strings
* check_experiment_folder (PathLike): checks, whether the parameter is
indeed a PathLike-object
"""
from os import PathLike

def check_input_list(inputs_list: list[dict]) -> None:
    """
    Raises a ValueError, in case some of the parameters provided by a user
    do not satisfy the required schema.
    ITEM 1:
        - file: path to the file the pipeline should preprocess
        - lemma: the dictionary form of a verb, the tokens of which the pipeline should gather
        - alias: the alias of a variety, the texts of which are in the file
    ...
    ITEM N:
        - file: path to the file the pipeline should preprocess
        - lemma: the dictionary form of a verb, the tokens of which the pipeline should gather
        - alias: the alias of a variety, the texts of which are in the file

    Params:
        inputs_list (list[dict]): a list of dictionaries that contain information about files
        in a dataset and which linguistic units, represented through their lemmata,
        the function should process by collecting their morphological features and
        morphological features of their immediate surrounding
    """
    
    if not isinstance(inputs_list, list) and not all(
        isinstance(
            i, dict
            ) and not set(["file", "lemma", "alias"]).issubset(set(i.keys())) for i in inputs_list
    ):
        raise ValueError("inputs_list should be a list of dictionaries, each containing " \
        f"keys for a file to load and a lemma to gather, received:\n{inputs_list}")

def check_glosses_list(glosses: list[str]) -> None:
    """
    Raises a ValueError in case the provided list of linguistic features is not a list of strings.

    Params:
        glosses (list[str]): a list of linguistic features to be used downstream
    """
    if not isinstance(glosses, list) or not all(
        isinstance(i, str) for i in glosses
    ):
        raise ValueError("glosses should be a list of strings, received:\n" \
        f"{glosses}")

def check_experiment_folder(experiment_folder: list[str]) -> None:
    """
    Raises a TypeError in case the experiment folder is not a PathLike-object
    """
    if not isinstance(experiment_folder, PathLike):
        raise TypeError("experiment_folder should be a PathLike object," \
        f"received {experiment_folder} of type {type(experiment_folder)}")