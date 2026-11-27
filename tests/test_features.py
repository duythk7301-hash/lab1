import numpy as np
import pandas as pd

from src.features import EmailMetadataFeatures


def test_metadata_uses_sender_receiver_and_numeric_url_count():
    frame = pd.DataFrame(
        {
            "subject": ["Sale!"],
            "body": ["FREE prize!!! $100 https://example.com"],
            "sender": ["Shop <sales@example.org>"],
            "receiver": ["Student <user@school.edu>"],
            "urls": [0],
        }
    )
    transformer = EmailMetadataFeatures().fit(frame)
    values = transformer.transform(frame)
    assert values.shape == (1, 10)
    assert np.all(values >= 0)
    names = transformer.get_feature_names_out().tolist()
    assert "has_receiver_domain" in names
    assert values[0, names.index("has_sender_domain")] > 0
    assert values[0, names.index("has_receiver_domain")] > 0
    assert values[0, names.index("url_count")] > 0


def test_url_column_zero_is_not_counted_as_one():
    frame = pd.DataFrame(
        {"subject": ["Notice"], "body": ["No link here"], "sender": [""], "receiver": [""], "urls": [0]}
    )
    values = EmailMetadataFeatures._extract(frame)
    assert values[0, EmailMetadataFeatures.NAMES.index("url_count")] == 0
