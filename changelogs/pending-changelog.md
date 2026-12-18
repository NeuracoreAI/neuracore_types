# Pending Release Notes

<!--
This file contains a human-written summary for the next release.
Append your changes below. This content will be included at the top of the release changelog.

Example: "This release adds support for multi-GPU training and improves streaming performance by 40%."
-->

## Summary

<!-- Append your summary here -->

`PredictBody` is the shared request body for model predict: a JSON array of synchronized points, or one synchronized point for older clients.

Add `LOCAL_TRAINING_RUN_REPORT_TIMEOUT_SECONDS` and an optional `idempotency_key` on `LocalTrainingJobRequest`, so a retried local job registration gets the same job back.
