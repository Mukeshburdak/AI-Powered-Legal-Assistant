"""Task 4 legal meeting semantic role classification and minutes generation."""

from vaidh.meetings.classifier import (
    DEFAULT_MEETING_BACKBONE,
    ContextualMeetingClassifier,
    MeetingTrainConfig,
    SpanExample,
    build_classifier_model,
    load_meeting_examples,
    predict_examples,
    train_and_evaluate_meeting_classifier,
)
from vaidh.meetings.minutes import generate_client_a_minutes, save_client_a_minutes

__all__ = [
    "ContextualMeetingClassifier",
    "DEFAULT_MEETING_BACKBONE",
    "MeetingTrainConfig",
    "SpanExample",
    "build_classifier_model",
    "generate_client_a_minutes",
    "load_meeting_examples",
    "predict_examples",
    "save_client_a_minutes",
    "train_and_evaluate_meeting_classifier",
]
