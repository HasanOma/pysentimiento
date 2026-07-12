from pysentimiento import create_analyzer

# Small model to keep the test fast (avoids a large model download).
TINY_MODEL = "hf-internal-testing/tiny-random-DistilBertForSequenceClassification"


def test_create_analyzer_with_model_name_and_no_lang_does_not_crash():
    # create_analyzer allows passing model_name without lang; predicting used
    # to raise KeyError(None) because lang was forced into preprocessing_args.
    analyzer = create_analyzer(model_name=TINY_MODEL, task="sentiment")
    assert analyzer.predict("hello world") is not None


def test_create_analyzer_respects_lang_from_preprocessing_args():
    analyzer = create_analyzer(
        model_name=TINY_MODEL,
        task="sentiment",
        preprocessing_args={"lang": "en"},
    )
    assert analyzer.preprocessing_args["lang"] == "en"
    assert analyzer.predict("hello @user") is not None
